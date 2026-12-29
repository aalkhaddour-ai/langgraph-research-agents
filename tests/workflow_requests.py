"""Decode the provider's actual wire schema when asserting permitted actions."""


def action_names(request):
    schema = request["text"]["format"]["schema"]
    branches = schema["properties"]["step"]
    names = set()
    for variant in branches.get("anyOf", [branches]):
        definition = schema["$defs"][variant["$ref"].split("/")[-1]]
        choices = definition["properties"]["action"]
        names.update(choices["enum"] if "enum" in choices else [choices["const"]])
    return names
