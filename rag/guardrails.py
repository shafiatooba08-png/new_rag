class NextBridgeGuardrail:


    def __init__(self):
        self.allowed_keywords = [
            "nextbridge",
            "provident",
            "fund",
            "employee",
            "policy",
            "handbook",
            "hr",
            "company",
            "benefit",
            "leave",
            "rule",
            "procedure"
        ]


    def check(self, question):

        question = question.lower()


        for keyword in self.allowed_keywords:

            if keyword in question:
                return True


        return False


    def rejection_message(self):

        return (
            "I can only answer questions related "
            "to NextBridge company documents."
        )