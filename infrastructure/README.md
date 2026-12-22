# Infrastructure

Existing services are configured independently. No container runtime, model
download or GPU server is started by the repository migration.

The existing external ChromaDB collection is deliberately left in place.
Configure a different database path using the existing backend settings only
after migrating or creating the corresponding index.

A Docker Compose deployment is not included until images, GPU runtime,
persistent mounts and database topology are confirmed.
