# What is the Model Context Protocol (MCP) and how it works

## Introduction

This explainer introduces the Model Context Protocol (MCP) to computer science students. MCP is a protocol that enables an LLM-powered application to access external context and capabilities. By standardizing how an LLM connects to data sources, services, and tools outside the model, MCP supports more grounded reasoning and richer, context-aware interactions. The protocol defines a modular architecture that separates data access (resources), model guidance (prompts), and executable actions (tools), all reachable through a uniform interface. This design helps students reason about how language models fit into real-world software ecosystems, where up-to-date information and specialized services reside beyond the model’s parameters. Understanding MCP is a step toward designing AI systems that combine the strengths of large reasoning with reliable external capabilities. [1]

## What MCP Is

MCP is a protocol that connects an LLM application to external context and capabilities. It provides a standard way to access external data and services from within a language model, enabling richer, more grounded reasoning and interactions. This aligns with a broader trend in AI toward model-context collaboration. [1][2]

## Core Architecture

At a high level, MCP has hosts, clients and servers. Servers expose resources, prompts and tools through JSON-RPC, over transports such as stdio and Streamable HTTP. This structure allows LLM-powered applications to query external capabilities. [1]

## Exposed Functionality: Resources, Prompts, and Tools

MCP servers expose three primary facets: resources, prompts, and tools. Resources are external data points or services; prompts guide model behavior; tools are executable capabilities. This separation helps MLPs interact with the external world reliably. [1]

## Communication Protocols and Transports

MCP uses JSON-RPC to expose its interfaces. Transports include standard input/output and Streamable HTTP, enabling flexible deployment in different environments and hosting scenarios. [1][2]

## Evolution and Current Status

The MCP 2026-07-28 release post notes that MCP introduced a deprecation of sampling features for new implementations, indicating ongoing evolution and modernization of the protocol. This shows MCP is actively maintained and adapting to developer needs. [2]

## References

1. [MCP architecture overview](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture)
2. [MCP 2026-07-28 release post](https://blog.modelcontextprotocol.io/posts/2026-07-28/)
