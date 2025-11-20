import importlib
import settings
from mutationOperator import MutationOperator
import trainGAN



def train_GAN_for_mutation(mutation_operator_name, configurarion):
    mutation_operator = MutationOperator(
        mutation_operator_name,
        settings.number_of_trainings,
        path_of_original_models = settings.path_of_models + '/original',
        path_of_mutated_models  = settings.path_of_models + '/' + mutation_operator_name,
        load_mutations = False
    )

    mutation = mutation_operator.loadMutationObject(configurarion)

    print("Training GAN for Mutation: " + mutation.name + " started: \n")

    importlib.reload(trainGAN)

    model_G, model_D = trainGAN.run_training(mutation)
    model_G.save_weights(mutation_operator.GAN_checkpoints_dir + '/model_G_' + mutation.name)
    model_D.save_weights(mutation_operator.GAN_checkpoints_dir + '/model_D_' + mutation.name)

    print("\nGenerator & Discriminator Models for Mutation: " + mutation.name + ' saved')



def load_mutaion_operator(mutation_operator_name):
    mutation_operator = MutationOperator(
        mutation_operator_name,
        settings.number_of_trainings,
        path_of_original_models = settings.path_of_models + '/original',
        path_of_mutated_models  = settings.path_of_models + '/' + mutation_operator_name,
        load_mutations = True
    )

    return mutation_operator