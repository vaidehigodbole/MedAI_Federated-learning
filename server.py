from model import MedAIModel

class Server:
    def __init__(self, input_size):
        self.global_model = MedAIModel(input_size)

    def aggregate(self, client_weights):
        avg_weights = {}

        # 🔥 Safe Federated Averaging
        for key in client_weights[0].keys():
            avg_weights[key] = sum([client[key] for client in client_weights]) / len(client_weights)

        self.global_model.load_state_dict(avg_weights)

    def get_global_weights(self):
        return self.global_model.state_dict()