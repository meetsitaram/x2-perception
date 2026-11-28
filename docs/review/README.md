# Reviewing the extended terrain map and its routes

The map is terrain-park `terrains/extended_v5` (the original 330 tiles of extended_v4k unchanged, plus stepping stones, nosed stairs,
wedge field, 4x4 pile, real-place stairs, loose debris, the obstacle course and slopes). Set `TP=<terrain-park checkout>`.

**Route browser** (`route_browser/`): every tile from above with its routes, filtered by section, level, kind of motion, route type,
original map or new, and what ACP's import selects.

    cd docs/review/route_browser && python3 -m http.server 8766        # then open http://localhost:8766
    python3 build_data.py $TP/terrains/extended_v5 [goal_tiles_v5.json]  # rebuild routes.json and sprites/ after the map changes

**Route sheets** (`extended_v5_routes/*.jpg`): MuJoCo renders with the X2 on the tile, one sheet per section (`eval/render_routes.py`).

**Simulator with robot placement**: drive the X2 with the gamepad through one tile of every section, and pick where it spawns.

    deploy/hiking/sim/run_sim.sh --policy acp --scene park_all --pad gamepad    # sim, gantry on, live picture on port 8768
    python3 deploy/hiking/sim/spawn_page.py --scene park_all --port 8767        # then open http://localhost:8767

On the page: click the map (drag for the facing), press "Place the robot here"; the robot is hung on the gantry at that spot.
The right stick turns the camera.
