# Model Context Protocol (MCP): An Explainer for CS Students

## Introduction

The Model Context Protocol (MCP) is a framework designed to connect a large language model (LLM) application to external context and capabilities. It outlines how an application can access external data, tools, and services to enrich reasoning and responses. In MCP, there are distinct roles: hosts that provide services, clients that request resources, and servers that mediate access to resources and prompts. This explainer uses MCP as described in the MCP architecture overview and related release notes. [1][2]

## Core Architecture

MCP’s core architecture comprises hosts, clients, and servers. Hosts expose resources (data, tools, prompts) and implement capabilities that a client may invoke. Clients request access to these resources, while servers mediate and enforce access, scripts, and policies over a protocol layer. The architecture enables LLM applications to interact with external context in a structured way, promoting modularity and reuse across different applications. This model is described in the MCP architecture overview. [1]

## Communication and Transports

Resources, prompts, and tools are exposed through JSON-RPC, enabling interoperable access over transports such as stdio and Streamable HTTP. This design allows LLMs to query external capabilities without embedding logic for each service directly in the LLM. The release notes note changes in sampling and data shape in a 2026 release, but the core transport mechanism remains JSON-RPC. [1][2]

## Data Model and Sampling

MCP reuses a data shape known as SamplingMessage, which aligns with earlier MCP schemas. The 2026 release introduced deprecation of the sampling feature for new MCP implementations, signaling a shift toward newer data-handling approaches while preserving legacy compatibility. This context comes from the MCP 2026-07-28 release post. [2]

## Release Notes and Evolution

Key updates include the 2026-07-28 release that deprecated MCP's sampling feature for new implementations, and a general evolution of the MCP ecosystem as it matures. The architecture overview documents core concepts such as hosts, clients, servers, and their interaction through JSON-RPC. [2]

## Takeaways for CS Students

For CS students, MCP illustrates a modular, service-oriented approach to extending LLM capabilities. By separating concerns—hosts (providers), clients (consumers), servers (mediators) and a transport protocol (JSON-RPC)—developers can build scalable systems that integrate external data and tools without hard-coding integration logic into the LLM. Key lessons include the importance of clean interfaces, protocol design, and maintaining backward compatibility as standards evolve. [1][2]

## References

1. [MCP architecture overview](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture)
2. [MCP 2026-07-28 release post](https://blog.modelcontextprotocol.io/posts/2026-07-28/)
