"""Sistema multiagente do Vega em LangGraph.

Da unidade ao sistema, na ordem em que cada parte depende da anterior:
- react: um agente como StateGraph (ToolNode + tools_condition); base de todos os outros;
- plan_execute: arquitetura alternativa de raciocínio, para comparação;
- supervisor: primeira composição, supervisor com subgraphs (versão antes do redesenho);
- hierarchical: versão final, com AgentTool, blackboard, consenso e aprovação humana.
"""
