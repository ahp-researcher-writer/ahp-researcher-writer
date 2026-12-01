# Model Context Protocol (MCP) Explainer for CS Students

## What MCP is

MCP provides a structured bridge between an LLM and external context and capabilities, enabling richer interactions with data, tools, and services. The architecture defines three roles—hosts, clients, and servers—and standardizes communication with JSON-RPC over transports such as stdio or Streamable HTTP. MCP servers expose resources, prompts, and tools through a uniform interface, making integration predictable across different components. This consistency supports reuse and easier experimentation in LLM-powered applications, and the design remains adaptable as MCP ecosystems grow and new capabilities are added. This design supports modularity and evolvability as MCP ecosystems grow, allowing new capabilities to be plugged in over time. [1][2]

## References

1. [MCP architecture overview](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture)
2. [MCP 2026-07-28 release post](https://blog.modelcontextprotocol.io/posts/2026-07-28/)
