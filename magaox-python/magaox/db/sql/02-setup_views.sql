CREATE OR REPLACE VIEW observations AS
WITH
  obs AS (
    SELECT
    ts,
    observing,
    email,
    "obsName" as obsName
    FROM telem_observer
    WHERE
    device = 'observers' AND
    "obsName" != ''
    ORDER BY ts DESC
  ),
  edges AS (
    SELECT
      ts,
      observing,
      LAG(ts) OVER (ORDER BY ts DESC),
      LAG(observing) OVER (ORDER BY ts DESC) AS next_paired_observing,
      email,
      obsName
    FROM obs
  ),
  transitions AS (
        SELECT ts, email, obsName, next_paired_observing as observing FROM edges WHERE observing != next_paired_observing
    ),
  spans AS (
    SELECT
      ts,
      LAG(ts) OVER (ORDER BY ts DESC) AS next_edge_ts,
        email,
        obsName,
      observing
    FROM transitions
    )
SELECT
    ts as start_ts,
  next_edge_ts as end_ts,
  email,
  obsName
FROM spans
WHERE
    observing = true
ORDER BY ts DESC;