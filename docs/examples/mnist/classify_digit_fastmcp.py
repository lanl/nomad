import asyncio
import sys

import torch
from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from mnist.adapter import Digit, DigitInput


async def main():
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "nomad", "serve", "--transport", "stdio", "mnist/nomad.yml"],
        keep_alive=False,
    )
    query = DigitInput(image=torch.eye(28))
    async with Client(transport) as client:
        response = await client.call_tool(
            "classify_digit", query.model_dump(mode="json")
        )
    prediction = Digit.model_validate(response.structured_content)
    print(prediction.model_dump_json())


if __name__ == "__main__":
    asyncio.run(main())
