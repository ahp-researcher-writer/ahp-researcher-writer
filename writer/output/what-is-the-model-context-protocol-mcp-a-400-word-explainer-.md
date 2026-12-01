# What is the Model Context Protocol (MCP)? A 400-word explainer for CS students

## Introduction

The Model Context Protocol (MCP) is a framework that lets a large language model (LLM) access external context and capabilities, enabling more informed and capable AI applications [1]. It defines a tripartite structure consisting of hosts, clients, and servers that coordinate data exchange and tooling [1]. The design emphasizes modularity and scalability: hosts offer data or services, clients use them, and servers expose resources through standardized interfaces [1].

## Core Architecture

MCP's core architecture centers on three roles: hosts (providing data or services), clients (consumers of those services), and servers (the intermediaries that expose resources via standardized interfaces). This separation supports modularity and scalable integration of external context into LLM workflows [1].

## Connecting to External Context

MCP servers expose resources, prompts, and tools through a JSON-RPC interface over transports such as stdio or Streamable HTTP, allowing LLMs to request information or actions from remote capabilities without embedding all logic inside the model [1].

## Resource Exposure and Transports

Through JSON-RPC, MCP servers expose resources, prompts, and tools. Supported transports include stdio and Streamable HTTP, which enable reliable communication channels between LLM-powered clients and external capability providers [1].

## Evolution and Notable Changes

The MCP 2026-07-28 release deprecated MCP's sampling feature for new MCP implementations, reflecting a shift in how data flows and how clients discover usable capabilities [2].

## Why MCP Matters for CS Students

For CS students, MCP demonstrates a concrete pattern for modular external context integration: decoupled hosts, clients, and servers, clear transport layers (JSON-RPC), and an evolving feature set that learners can map to real-world API design and LLM augmentation [1][2].

## References

1. [MCP architecture overview](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture)
2. [MCP 2026-07-28 release post](https://blog.modelcontextprotocol.io/posts/2026-07-28/)
