"""
Step 1: turn the 2.2 GB Bike_NYC.pkl into a small file the RL environment can use.

Why zones instead of 3 single stations?
  A single busy station sends only ~10% of its trips to any two other busy stations,
  so a 3-station "closed" system would be unrealistic. Grouping all 820 stations into
  3 geographic zones means (almost) every trip starts AND ends inside our system,
  so the bike count is conserved and the simulator stays honest.

Output: data/zones.npz with
  demand      (days, 24, 3)  hourly pickups per zone for each weekday, scaled to our toy fleet
  raw_demand  (days, 24, 3)  same, unscaled (real trip counts)
  dest_prob   (3, 3)         P(trip ends in zone j | starts in zone i)
  dates       (days,)        the calendar date of each row
  zone_names, zone_centers, station_zone, demand_scale
"""
import sys
import pickle
import numpy as np

SRC = "./data/Bike_NYC.pkl"

# usage: python prepare_data.py [n_zones] [n_bikes]
#   default 3 zones -> data/zones.npz, else data/zones{n}.npz
#   with n_bikes, demand is scaled so each bike sees RENTALS_PER_BIKE rentals a day
#   (the ratio of the 6-zone, 26-bike setup), so a bigger fleet is not an easier problem
RENTALS_PER_BIKE = 125.8 / 26
LAST_DAYS = 365          # use the most recent year of data
TARGET_PEAK = 6.0        # after scaling, the average busiest zone-hour has ~6 rentals
SEED = 0


def kmeans(points, k, seed=0, iters=100, restarts=10):
    """Tiny k-means so we don't need scikit-learn. Keeps the best of several random starts."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        centers = points[rng.choice(len(points), k, replace=False)]
        for _ in range(iters):
            labels = np.argmin(((points[:, None] - centers[None]) ** 2).sum(-1), axis=1)
            new = np.array([points[labels == c].mean(0) if np.any(labels == c) else centers[c]
                            for c in range(k)])
            if np.allclose(new, centers):
                break
            centers = new
        inertia = ((points - centers[labels]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, labels, centers)
    return best[1], best[2]


def prepare(n_zones=3, n_bikes=None, out="./data/zones.npz"):
    """Cluster stations into n_zones zones and save hourly demand scaled to an n_bikes fleet."""
    print("Loading pickle (takes a minute)...")
    with open(SRC, "rb") as f:
        d = pickle.load(f)

    traffic = d["Node"]["TrafficNode"]                 # (5-min steps, 820) pickups
    od_month = d["Node"]["TrafficMonthlyInteraction"]  # (51 months, 820, 820) origin->dest trips
    info = d["Node"]["StationInfo"]                    # [id, first_seen, lat, lng, name]
    start = np.datetime64(d["TimeRange"][0])
    n_stations = traffic.shape[1]

    # 5-minute counts -> hourly counts, shape (days, 24, stations)
    steps_per_day = 24 * 60 // d["TimeFitness"]
    n_days = traffic.shape[0] // steps_per_day
    hourly = traffic[: n_days * steps_per_day].reshape(n_days, 24, -1, n_stations).sum(2)
    dates = start + np.arange(n_days).astype("timedelta64[D]")

    # keep the last year, weekdays only (weekends have a different rhythm)
    hourly, dates = hourly[-LAST_DAYS:], dates[-LAST_DAYS:]
    weekday = ((dates.astype("datetime64[D]").view("int64") - 4) % 7) < 5  # 1970-01-01 was a Thursday
    hourly, dates = hourly[weekday], dates[weekday]

    # cluster stations that were active in this year into zones by location
    active = hourly.sum((0, 1)) > 0
    latlng = np.array([[s[2], s[3]] for s in info], dtype=float)
    xy = latlng * [1.0, np.cos(np.radians(40.7))]       # make degrees roughly equal distance
    labels_active, _ = kmeans(xy[active], n_zones, seed=SEED)

    # order zones south -> north so names are stable
    lat_means = [latlng[active][labels_active == z, 0].mean() for z in range(n_zones)]
    order = np.argsort(lat_means)
    remap = np.empty(n_zones, int)
    remap[order] = np.arange(n_zones)
    station_zone = np.full(n_stations, -1)
    station_zone[active] = remap[labels_active]
    zone_names = np.array(["South", "Middle", "North"] if n_zones == 3
                          else [f"Z{z+1}" for z in range(n_zones)])

    # hourly pickups per zone
    onehot = np.zeros((n_stations, n_zones))
    onehot[active, station_zone[active]] = 1
    raw_demand = hourly @ onehot                          # (days, 24, zones)

    # where do trips from each zone end up? (last 12 months of the OD matrix)
    od = od_month[-12:].sum(0).astype(float)
    od_zone = onehot.T @ od @ onehot                      # (zones, zones)
    kept = od_zone.sum() / od.sum()
    dest_prob = od_zone / od_zone.sum(1, keepdims=True)

    # scale real counts down to a toy fleet size so a Q-table stays small
    mean_profile = raw_demand.mean(0)                     # (24, zones)
    demand_scale = (TARGET_PEAK / mean_profile.max() if n_bikes is None
                    else RENTALS_PER_BIKE * n_bikes / mean_profile.sum())
    demand = raw_demand * demand_scale

    zone_centers = np.array([latlng[station_zone == z].mean(0) for z in range(n_zones)])
    trips = hourly.sum((0, 1))
    zone_busiest = np.array([info[np.where(station_zone == z)[0][np.argmax(trips[station_zone == z])]][4]
                             for z in range(n_zones)])          # busiest station: a readable zone label

    np.savez(
        out,
        demand=demand, raw_demand=raw_demand, dest_prob=dest_prob,
        dates=dates.astype(str), zone_names=zone_names, zone_centers=zone_centers,
        station_zone=station_zone, demand_scale=demand_scale, zone_busiest=zone_busiest,
    )

    # ---- summary ----
    print(f"\nSaved {out}: {len(dates)} weekdays, {dates[0]} .. {dates[-1]}")
    print(f"Trips that start and end inside our zones: {kept:.1%}")
    print(f"Demand scale: 1 toy rental = {1/demand_scale:.0f} real trips\n")
    for z in range(n_zones):
        members = np.where(station_zone == z)[0]
        busiest = members[np.argsort(-hourly.sum((0, 1))[members])[:3]]
        print(f"Zone {z} ({zone_names[z]}): {len(members)} stations, "
              f"centre {zone_centers[z].round(3)}, e.g. {[info[i][4] for i in busiest]}")
    print(f"\nAverage daily rentals wanted (scaled): {demand.sum((1, 2)).mean():.1f}")
    print("\nP(destination zone | origin zone):")
    print(np.round(dest_prob, 3))
    print("\nAverage scaled demand by hour (rows=hour, cols=zones):")
    for h in range(0, 24, 3):
        print(f"  {h:02d}:00  {np.round(mean_profile[h] * demand_scale, 2)}")


def main():
    n_zones = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    n_bikes = int(sys.argv[2]) if len(sys.argv) > 2 else None
    prepare(n_zones, n_bikes, "./data/zones.npz" if n_zones == 3 else f"./data/zones{n_zones}.npz")


if __name__ == "__main__":
    main()
