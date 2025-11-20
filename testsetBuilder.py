import os.path
import tensorflow as tf
from generator import Generator
from datasetUtils import *
import mutationProperties
from mutationOperator import MutationOperator
import settings
import time



def generate_data_by_GAN(generator_model_path, test_data):
    images, labels = test_data
    G_model = Generator()
    G_model.load_weights(generator_model_path)

    perturbation = G_model(images, training=False)
    p_images = perturbation + images
    p_images = tf.clip_by_value(p_images, 0, 1)

    generated_data = [p_images, labels]
    
    return generated_data


def replace_generated_data(mutation, test_data, generated_data, replaced_args_list, replaced_number):
    images, labels = test_data
    generated_images, _ = generated_data
    original_preds, mutated_preds = mutation.calculatePredictions(generated_data)

    original_true_pred_count = tf.zeros([10000, 10])
    mutated_true_pred_count = tf.zeros([10000, 10])
    
    for original_pred in original_preds:
        original_y_true = tf.one_hot(indices=labels, depth=10)
        original_y_pred = tf.one_hot(indices=original_pred, depth=10)

        original_true_pred_count += (original_y_true*original_y_pred)

    for mutated_pred in mutated_preds:
        mutated_y_true = tf.one_hot(indices=labels, depth=10)
        mutated_y_pred = tf.one_hot(indices=mutated_pred, depth=10)
        
        mutated_true_pred_count += (mutated_y_true*mutated_y_pred)
    

    diff = original_true_pred_count - mutated_true_pred_count
    max_diff = tf.math.reduce_max(diff, axis=1)
    args = tf.argsort(max_diff,  direction='DESCENDING')

    replaced_count = 0
    replaced_i = 0
    while replaced_count < replaced_number:
        arg = args[replaced_i]
        if arg not in replaced_args_list:
            images = tf.tensor_scatter_nd_update(images, indices=[[arg]], updates=[generated_images[arg]])
            replaced_args_list.append(arg)
            replaced_count += 1

        replaced_i += 1

    replaced_test_data = images, labels

    return replaced_test_data, replaced_args_list


def generate_test_data_for_mutation_operator(mutation_operator, test_data, replaced_args_list, replaced_number):
    checkpoints_dir = mutation_operator.GAN_checkpoints_dir
    for configuration in mutation_operator.properties['configurations']:
        mutation_name = mutation_operator.getMutationName(configuration)
        generator_model_path = checkpoints_dir + '/model_G_' + mutation_name
        if os.path.isfile(generator_model_path + '.index'):
            mutation = mutation_operator.loadMutationObject(configuration)
            generated_data = generate_data_by_GAN(generator_model_path, test_data)

            test_data, replaced_args_list = replace_generated_data(
                mutation, 
                test_data, 
                generated_data, 
                replaced_args_list, 
                replaced_number
            )

    return test_data, replaced_args_list


def generate_test_data(mutation_operator_objects, replaced_number):
    test_dataset = mnist_test_dataset(batch_size=10000)
    iterator = iter(test_dataset)
    test_data = iterator.get_next()

    replaced_args_list = []
    for mutation_operator in mutation_operator_objects:
        test_data, replaced_args_list = generate_test_data_for_mutation_operator(
            mutation_operator, 
            test_data, 
            replaced_args_list,
            replaced_number
        )

    return test_data



def list_of_mutation_operaters_for_testset_generation():
    # 
    mutation_operator_names =  mutationProperties.mutation_operator_names
    
    mutation_operator_objects = []
    for mutation_operator_name in mutation_operator_names:
        mutation_operator = MutationOperator(
            mutation_operator_name,
            settings.number_of_trainings,
            path_of_original_models = settings.path_of_models + '/original',
            path_of_mutated_models  = settings.path_of_models + '/' + mutation_operator_name,
            load_mutations = False
        )

        mutation_operator_objects.append(mutation_operator)

    return mutation_operator_objects



def build_testset(replaced_number):
    start_time = time.time()

    mutation_operator_objects = list_of_mutation_operaters_for_testset_generation()
    
    images, labels = generate_test_data(mutation_operator_objects, replaced_number)
    
    testset = tf.data.Dataset.from_tensor_slices((images, labels))
    
    generated_testset_path = './generatedTestSets/generated_testset_' + str(replaced_number)
    testset.save(generated_testset_path)

    build_time_seconds_float = time.time() - start_time
    build_time_seconds = int(build_time_seconds_float)
    print('TestSet built in {} minutes and {} seconds.'.format(int(build_time_seconds/60), build_time_seconds%60))
    print("\nGenerated TestSet Saved in " + generated_testset_path + " Directory.")


def generated_testset(replaced_number, batch_size):

    try:
        generated_testset_path = './generatedTestSets/generated_testset_' + str(replaced_number)
        testset = tf.data.Dataset.load(generated_testset_path)

        testset = testset.batch(batch_size)
        
    except Exception as e:
        print("Testset Not Found!")

    
    return testset

    








