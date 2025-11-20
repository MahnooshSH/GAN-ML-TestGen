from mutation import Mutation
from mutationProperties import mnist_mutation_properties

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)



class MutationOperator:
    def __init__(self, name, number_of_trainings, path_of_original_models, path_of_mutated_models , load_mutations=True):
        self.name = name
        self.number_of_trainings = number_of_trainings
        self.path_of_original_models = path_of_original_models
        self.path_of_mutated_models = path_of_mutated_models

        self.properties = mnist_mutation_properties[self.name]
        
        if (load_mutations):
            self.mutation_objects = self.__getMutationObjects()
        
        self.GAN_checkpoints_dir = './GAN_checkpoints/checkpoints-' + str(self.number_of_trainings) + '/' + self.name
        

    def __getMutationObjects(self):
        mutation_objects = []
        for configuration in self.properties['configurations']:
            mutation = self.loadMutationObject(configuration)
            mutation_objects.append(mutation)

        return mutation_objects


    def loadMutationObject(self, configuration):
        mutation_name = self.getMutationName(configuration)
        return Mutation(
            mutation_name, 
            self.number_of_trainings, 
            configuration, 
            self.path_of_original_models, 
            self.path_of_mutated_models
        )
    

    def getMutationName(self, configuration):
        return self.properties['file_name_prefix'] + str(configuration)
        
    






