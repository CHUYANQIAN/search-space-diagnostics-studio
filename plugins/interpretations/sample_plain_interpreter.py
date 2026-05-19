INTERPRETER_NAME = "SamplePlainInterpreter"
TARGET_TYPE = "overall"


def interpret(target_name, data, context=None, mode="preliminary", language="zh"):
    return {
        "preliminary": "Sample plugin: read search value together with confidence; do not treat it as a best-parameter guarantee.",
        "detailed": "This sample interpreter demonstrates how a project can override or add interpretation text without changing core code.",
    }
