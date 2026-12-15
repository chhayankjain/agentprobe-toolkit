"""A small support agent written the way many apps are: no test hooks.

The model comes from a factory, the agent imports the factory and the tool list
by name, and the built agent is cached. The tests next to this package show
where to put AgentProbe's wrapped tools and scripted model.
"""
