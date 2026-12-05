CREATE TABLE IF NOT EXISTS sensors_raw (
    id            BIGINT PRIMARY KEY,
    product_id    VARCHAR(20) NOT NULL,
    product_type  CHAR(1),
    air_temp_k    REAL,
    process_temp_k REAL,
    rotational_speed_rpm REAL,
    torque_nm     REAL,
    tool_wear_min INT,
    machine_failure SMALLINT NOT NULL DEFAULT 0,
    twf           SMALLINT,
    hdf           SMALLINT,
    pwf           SMALLINT,
    osf           SMALLINT,
    rnf           SMALLINT,
    loaded_at     TIMESTAMP NOT NULL DEFAULT now()
);

COMMENT ON TABLE sensors_raw IS 'Сырые данные датчиков AI4I 2020, история отказов оборудования за 7 дней';