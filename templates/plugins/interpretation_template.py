INTERPRETER_NAME = "MyInterpreter"
TARGET_TYPE = "chart"


def interpret(target_name, data, context=None, mode="preliminary", language="zh"):
    return {
        "preliminary": f"Custom preliminary interpretation for {target_name}.",
        "detailed": f"Custom detailed interpretation for {target_name}.",
    }
