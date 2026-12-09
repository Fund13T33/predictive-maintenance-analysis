-- Predictive Maintenance: SQL analysis (SQLite syntax; works in most SQL engines with small tweaks)
-- Table: machines (loaded from ai4i2020.csv). Columns renamed to snake_case in 02_model.py / load step.

-- 1. Overall failure rate
SELECT COUNT(*) AS total_runs,
       SUM(machine_failure) AS failures,
       ROUND(100.0 * SUM(machine_failure) / COUNT(*), 2) AS failure_rate_pct
FROM machines;

-- 2. Failure rate by product quality type (L = low, M = medium, H = high)
SELECT type,
       COUNT(*) AS runs,
       SUM(machine_failure) AS failures,
       ROUND(100.0 * SUM(machine_failure) / COUNT(*), 2) AS failure_rate_pct
FROM machines
GROUP BY type
ORDER BY failure_rate_pct DESC;

-- 3. Failure rate by tool wear band
SELECT CASE WHEN tool_wear_min < 50  THEN '1: 0-49'
            WHEN tool_wear_min < 100 THEN '2: 50-99'
            WHEN tool_wear_min < 150 THEN '3: 100-149'
            WHEN tool_wear_min < 200 THEN '4: 150-199'
            ELSE '5: 200+' END AS tool_wear_band,
       COUNT(*) AS runs,
       SUM(machine_failure) AS failures,
       ROUND(100.0 * SUM(machine_failure) / COUNT(*), 2) AS failure_rate_pct
FROM machines
GROUP BY tool_wear_band
ORDER BY tool_wear_band;

-- 4. Failure rate by torque band
SELECT CASE WHEN torque_nm < 30 THEN '1: <30'
            WHEN torque_nm < 40 THEN '2: 30-39'
            WHEN torque_nm < 50 THEN '3: 40-49'
            WHEN torque_nm < 60 THEN '4: 50-59'
            ELSE '5: 60+' END AS torque_band,
       COUNT(*) AS runs,
       SUM(machine_failure) AS failures,
       ROUND(100.0 * SUM(machine_failure) / COUNT(*), 2) AS failure_rate_pct
FROM machines
GROUP BY torque_band
ORDER BY torque_band;

-- 5. Which failure modes cause the failures?
-- TWF tool wear | HDF heat dissipation | PWF power | OSF overstrain | RNF random
SELECT 'Tool wear (TWF)' AS failure_mode, SUM(twf) AS events FROM machines
UNION ALL SELECT 'Heat dissipation (HDF)', SUM(hdf) FROM machines
UNION ALL SELECT 'Power (PWF)', SUM(pwf) FROM machines
UNION ALL SELECT 'Overstrain (OSF)', SUM(osf) FROM machines
UNION ALL SELECT 'Random (RNF)', SUM(rnf) FROM machines
ORDER BY events DESC;

-- 6. Heat dissipation risk: small temperature gap + low speed
SELECT CASE WHEN (process_temp_k - air_temp_k) < 8.6 AND rpm < 1380
            THEN 'Low delta-T and low speed' ELSE 'Other' END AS condition,
       COUNT(*) AS runs,
       SUM(hdf) AS heat_failures,
       ROUND(100.0 * SUM(hdf) / COUNT(*), 2) AS hdf_rate_pct
FROM machines
GROUP BY condition;

-- 7. Power failures: mechanical power = torque x angular speed (W)
SELECT CASE WHEN torque_nm * rpm * 2 * 3.14159265 / 60 < 3500 THEN 'Below 3.5 kW'
            WHEN torque_nm * rpm * 2 * 3.14159265 / 60 > 9000 THEN 'Above 9 kW'
            ELSE 'Normal 3.5-9 kW' END AS power_zone,
       COUNT(*) AS runs,
       SUM(pwf) AS power_failures,
       ROUND(100.0 * SUM(pwf) / COUNT(*), 2) AS pwf_rate_pct
FROM machines
GROUP BY power_zone;
