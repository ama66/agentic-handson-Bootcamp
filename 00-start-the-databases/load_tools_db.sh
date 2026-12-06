#!/bin/bash
set -e
psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d tools_database -f /seed/01_inventory.sql
psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d tools_database -f /seed/02_shopping_cart.sql
