CREATE TABLE IF NOT EXISTS daily_prices (
    ticker  text           NOT NULL,
    day     date           NOT NULL,
    open    double precision NOT NULL,
    high    double precision NOT NULL,
    low     double precision NOT NULL,
    close   double precision NOT NULL,
    volume  bigint         NOT NULL,
    PRIMARY KEY (ticker, day)
) PARTITION BY RANGE (day);

CREATE TABLE IF NOT EXISTS daily_prices_default PARTITION OF daily_prices DEFAULT;

CREATE TABLE IF NOT EXISTS tickers (
    ticker text PRIMARY KEY,
    first_day date,
    last_day date
);
