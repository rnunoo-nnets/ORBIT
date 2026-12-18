# Data dictionary (selected tables)

**cells.parquet** – h3 (string, res 9), county_fips, lat/lon (centroid), h3_r5..h3_r8 (parents), area_km2, n_blocks (2020 block centroids in cell), near_block, candidate_eligible.
**cell_acs.parquet** – population, households, owner_hh, renter_hh, owner/renter_no_vehicle, employed, unemployed, labor_force, agg_income_est (USD, bracket midpoints, $300k top-coded assumption), hh_inc_100k_plus, hh_inc_u30k (allocated, additive);
bg_median_hh_income (+moe), bg_median_home_value, bg_median_age (dominant block group, nonadditive); acs_vintage.
**cell_lodes_year.parquet** – per lodes_year: rac_/wac_ jobs, earnings bands (low ≤$1,250/mo, mid, high >$3,333/mo), retail, finance, professional, health, accommodation/food, age bands.
**branches.parquet** – year, branch_id (FDIC UNINUMBR), cert, rssd, holding_company, bank_name, branch_name, address, city, state, zip, county_fips, service_type (BRSERTYP), deposits_k (DEPSUMBR, $ thousands),
lat/lon, coord_source (same year / other year), h3, established, acquired, brnum, is_main_office, bank_assets_k, flag_booking_outlier (>99.5th pct of year), flag_zero_deposits, first_year, last_year, de_novo_in_window.
**branch_ring_year.parquet** – per (h3, year): br_k{0,1,2,3,5} branch counts, dep_k* deposits, banks_k* distinct institutions within H3 k-rings.
**serving/cell_layers.parquet** – map layers incl. demand_potential_k (modeled), outside_share (modeled), min_to_branch_proxy (derived proxy), potential_y3_k (forecast), standalone_capture_k (modeled), quality flags.
**serving/branch_forecasts.parquet** – branch_id, year 2027-2031, forecast_k, lo80_k, hi80_k, model, assumed_market_growth.
**serving/candidate_scores.parquet** – y1..y5 forecasts and 80% bounds, standalone_capture_k, interval_log_ratio, model.
