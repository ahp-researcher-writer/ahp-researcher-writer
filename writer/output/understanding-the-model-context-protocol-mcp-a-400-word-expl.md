# Understanding the Model Context Protocol (MCP): A 400‑word explainer for CS students

## What MCP is

MCP, or the Model Context Protocol, is a framework that connects an LLM-powered application to external context and capabilities [1]. It defines how an LLM can access external resources and tools, moving beyond a closed sandbox to a context-aware workflow through a structured, service-oriented architecture [1]. In MCP, the ecosystem is built from three core roles: hosts, which expose resources and capabilities; clients, which request those resources; and servers, which mediate between hosts and clients to translate requests into actions [1]. This separation supports modularity: different hosts can offer different capabilities, and clients can be swapped without changing the underlying server logic [1]. The result is a scalable path to integrate external data, prompts, and tools into LLM interactions [1]. The protocol is designed to be transport- and language-agnostic, enabling flexible deployment across different environments and tooling stacks [1]. Organizations can evolve their MCP ecosystems by adding new hosts and updating servers without changing client code, supporting ongoing expansion of external capabilities [1].

## Core architecture (hosts, clients, servers)

The MCP architecture consists of three roles: hosts (which expose resources and capabilities), clients (which request those resources), and servers (which mediate between hosts and clients). This tripartite model enables modular, scalable integration of external context into LLM workflows [1].

## Communication and transports (JSON-RPC, stdio, HTTP)

MCP servers expose resources, prompts, and tools via JSON-RPC, enabling protocol-agnostic, language-agnostic interoperation. Transports include standard streams (stdio) and Streamable HTTP, which carry requests and responses between clients and servers [1].

## Versioning and recent changes (sampling feature)

The 2026-07-28 MCP release deprecated MCP's sampling feature for new implementations, reflecting an evolution in how contexts are sampled or selected. Note that some existing systems (e.g., AHP v1) may still reuse the older SamplingMessage data shape [1].

## Implications for building LLM-powered apps

For CS students, MCP offers a blueprint for integrating LLMs with external data and tools. By separating concerns into hosts, clients, and servers and choosing appropriate transports (JSON-RPC over stdio or HTTP), developers can build context-aware applications that scale [1].

## References

1. [MCP architecture overview](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture)
