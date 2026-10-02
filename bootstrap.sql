-- One-time local setup, run as the postgres superuser. The table is created by db.py on first use.
CREATE USER liq_user WITH PASSWORD 'liq_dev_password';
CREATE DATABASE liq_db OWNER liq_user;
