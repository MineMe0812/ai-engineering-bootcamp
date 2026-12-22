from database import engine

pool = engine.pool

print("Pool size:", pool.size())
print("Maximum overflow:", pool._max_overflow)
print("Pool timeout:", pool._timeout)
print("Pool recycle:", pool._recycle)
print("Pre-ping:", pool._pre_ping)