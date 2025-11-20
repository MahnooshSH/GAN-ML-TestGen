import os.path
import tensorflow as tf
import numpy as np
import pandas as pd
import tensorflow_gan as tfgan
from tensorflow_gan.examples.mnist import util as tensorflow_gan_mnist_util
import mutationProperties
from mutationOperator import MutationOperator
from datasetUtils import *
from testsetBuilder import *
import settings




# result_dataset_evaluation
def result_dataset_evaluation(mutation_operator, dataset, dataset_name):
    results = []
    for mutation in mutation_operator.mutation_objects:

        is_killed, p_value, effect_size = np.asarray(
            mutation.checkKillabilityOfDataset(dataset)
        )

        results.append(
            {
                'Mutation configuration': mutation.configuration,
                'Mutation Name': mutation.name,
                
                'is_killed': is_killed,
                'p_value': p_value,
                'effect_size': effect_size,
            }
        )

    dataset_evaluation_df = pd.DataFrame(results)
    dataset_evaluation_df = dataset_evaluation_df.astype({'is_killed': 'int32'})

    csv_file_path = './results/dataset_evaluation/' + dataset_name + '_evaluation/' + dataset_name + '_evaluation_on_' + mutation_operator.name + '.csv'
    dataset_evaluation_df.to_csv(csv_file_path, index=False)
    
    return dataset_evaluation_df
    

# load_dataset_killed_info
def load_dataset_killed_info(mutation_operator_name, dataset, dataset_name):
    csv_file_path = './results/dataset_evaluation/' + dataset_name + '_evaluation/' + dataset_name + '_evaluation_on_' + mutation_operator_name + '.csv'
    
    if os.path.isfile(csv_file_path):
        killed_info_df = pd.read_csv(csv_file_path, usecols=[
            'Mutation configuration', 
            'is_killed',
        ])
    else:
        mutation_operator = MutationOperator(
            mutation_operator_name,
            settings.number_of_trainings,
            path_of_original_models = settings.path_of_models + '/original',
            path_of_mutated_models  = settings.path_of_models + '/' + mutation_operator_name,
            load_mutations = True
        )
        killed_info_df = result_dataset_evaluation(mutation_operator, dataset, dataset_name)

    return killed_info_df


# mutation_score_of_testset
def mutation_score_of_testset(mutation_operator_name, trainset, trainset_name, testset, testset_name):
    mutation_operator = MutationOperator(
        mutation_operator_name,
        settings.number_of_trainings,
        path_of_original_models = settings.path_of_models + '/original',
        path_of_mutated_models  = settings.path_of_models + mutation_operator_name,
        load_mutations = False
    )

    trainset_killed_info_df = load_dataset_killed_info(mutation_operator_name, trainset, trainset_name)
    testset_killed_info_df = load_dataset_killed_info(mutation_operator_name, testset, testset_name)
        
    # configurations = mutation_operator.properties['configurations']
    # configurations.reverse()
    
    if mutation_operator.properties['search_type'] == 'binary':

        upper_bound = mutation_operator.properties['upper_bound']
        trainset_killed_bound = upper_bound
        testset_and_trainset_killed_bound = upper_bound

        trainset_killed_bound_lock = False
        testset_and_trainset_killed_bound_locked = False


        for index, _ in trainset_killed_info_df[::-1].iterrows():
            trainset_killed_status = trainset_killed_info_df.iloc[index]
            testset_killed_status = testset_killed_info_df.iloc[index]

            configuration = testset_killed_status['Mutation configuration']

            if trainset_killed_status['is_killed'] and not trainset_killed_bound_lock:
                trainset_killed_bound = configuration
            elif not trainset_killed_status['is_killed']:
                trainset_killed_bound_lock = True

            if (trainset_killed_status['is_killed'] and 
                testset_killed_status['is_killed'] and 
                not testset_and_trainset_killed_bound_locked):
                testset_and_trainset_killed_bound = configuration
            
            if not testset_killed_status['is_killed']:
                testset_and_trainset_killed_bound_locked = True

            if not trainset_killed_status['is_killed']:
                testset_and_trainset_killed_bound_locked = True


        mutation_score = tf.math.divide_no_nan(
            (upper_bound - testset_and_trainset_killed_bound), 
            (upper_bound - trainset_killed_bound)
        )

    else:
        trainset_killed_sum = 0
        testset_and_trainset_killed_sum = 0
        for index, _ in trainset_killed_info_df.iterrows():
            trainset_killed_status = trainset_killed_info_df.iloc[index]
            testset_killed_status = testset_killed_info_df.iloc[index]
            trainset_killed_sum += trainset_killed_status['is_killed']
            testset_and_trainset_killed_sum += testset_killed_status['is_killed']*trainset_killed_status['is_killed']

        mutation_score = tf.math.divide_no_nan(
            testset_and_trainset_killed_sum, 
            trainset_killed_sum
        )

    

    return mutation_score


# result_mutation_score
def result_mutation_score(trainset, trainset_name, testset, testset_name):
    results = []
    for mutation_operator_name in mutationProperties.mutation_operator_names:
        mutation_score = mutation_score_of_testset(mutation_operator_name, trainset, trainset_name, testset, testset_name)
        results.append(
            {
                'Mutation Operator': mutation_operator_name,
                'Mutation Score': mutation_score.numpy(),
                # 'Mutation Score': (tf.round(mutation_score*100)/100).numpy(),
            }
        )

    mutation_score_df = pd.DataFrame(results)
    
    # mutation_score_df = mutation_score_df.astype({'Mutation Score': 'int32'})

    csv_file_path = './results/testset_mutation_score/mutation_score_of_' + testset_name  + '.csv'
    mutation_score_df.to_csv(csv_file_path, index=False)
    
    return mutation_score_df


# inception_score_of_generated_images_by_GAN
def inception_score_of_generated_images_by_GAN(generator_model_path, data):
    generated_data = generate_data_by_GAN(generator_model_path, data)
    generated_images, _ = generated_data

    inception_score =tensorflow_gan_mnist_util.mnist_score(generated_images, num_batches=1)

    return inception_score


# frechet_inception_distance_of_generated_images_by_GAN
def frechet_inception_distance_of_generated_images_by_GAN(generator_model_path, data):
    generated_data = generate_data_by_GAN(generator_model_path, data)

    real_images, _ = data
    generated_images, _ = generated_data

    frechet_inception_distance = tensorflow_gan_mnist_util.mnist_frechet_distance(real_images, generated_images, num_batches=1)

    return frechet_inception_distance


# result_GAN_evaluation
def result_GAN_evaluation():
    test_dataset = mnist_test_dataset(batch_size=10000)
    iterator = iter(test_dataset)
    data = iterator.get_next()

    GAN_evaluation_result = []

    for mutation_operator_name in mutationProperties.mutation_operator_names:
        mutation_operator = MutationOperator(
            mutation_operator_name,
            settings.number_of_trainings,
            path_of_original_models = settings.path_of_models + '/original',
            path_of_mutated_models  = settings.path_of_models + '/' + mutation_operator_name,
            load_mutations = False
        )
        checkpoints_dir = mutation_operator.GAN_checkpoints_dir
        for configuration in mutation_operator.properties['configurations']:
            generator_model_name = 'model_G_' + mutation_operator.getMutationName(configuration)
            generator_model_path = checkpoints_dir + '/' + generator_model_name

            if os.path.isfile(generator_model_path + '.index'):
                inception_score = inception_score_of_generated_images_by_GAN(generator_model_path, data)
                frechet_inception_distance =  frechet_inception_distance_of_generated_images_by_GAN(generator_model_path, data)

                GAN_evaluation_result.append(
                    {
                        'Model Name':generator_model_name,
                        'Inception Score (IS)': inception_score.numpy(),
                        'Frechet Inception Distance (FID)': frechet_inception_distance.numpy(),
                    }
                )

    GAN_evaluation_result_df = pd.DataFrame(GAN_evaluation_result)

    csv_file_path = './results/GAN_evaluation/evaluation_metrics_of_GAN_models.csv'
    GAN_evaluation_result_df.to_csv(csv_file_path, index=False)
    
    return GAN_evaluation_result_df







