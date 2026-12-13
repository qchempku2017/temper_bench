"""Submit bundles and retain recoverable histories of local and remote
execution.

Use ``manager.JobManager`` to submit, inspect, synchronize, and retry
attempts. ``store.JobStore`` reads their local JSON records, represented
by ``schemas.records.JobRecord``. Configure execution resources and MLFF
software through ``schemas.resources.RemoteResource`` and
``schemas.resources.RuntimeEnvironment``.

The ``temper.entrypoints.job`` module supplies the ``temper_bench job``
commands. Remote dependencies are loaded only when the manager needs
``dispatcher.DispatcherBackend``; reading local history does not require
dpdispatcher or a remote connection.
"""
