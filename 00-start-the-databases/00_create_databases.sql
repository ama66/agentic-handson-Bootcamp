-- run once as the postgres superuser (docker-compose does this automatically)
CREATE DATABASE tools_database OWNER langgraph_user;
-- langgraph_db (checkpointer) is created by POSTGRES_DB in docker-compose
