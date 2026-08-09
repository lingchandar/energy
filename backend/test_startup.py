from app.main import startup_event
import asyncio

async def test():
    print("Testing startup...")
    await startup_event()
    print("Startup complete!")

asyncio.run(test())
