import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
# from keras.engine.sequential import training
import time
import pandas as pd
import csv
import matplotlib.pyplot as plt

from datasetUtils import *
from generator import Generator
from discriminator import Discriminator
from mutationLosses import *



# Dataset
BATCH_SIZE = 512
train_dataset = mnist_train_dataset(batch_size=BATCH_SIZE)
test_dataset = mnist_test_dataset(batch_size=BATCH_SIZE)


# Generator & Discriminator
model_G = Generator()
model_D = Discriminator()


# Criterion
criterion = tf.keras.losses.BinaryCrossentropy(from_logits=False)


# Optimizer
generator_optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001, weight_decay=0.001)
discriminator_optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)


# Train Gan

EPOCHS = 30

def run_training(mutation_object):

    start_time = time.time()

    columns = [
      'epoch_number',
      "train_loss_D", 
      "train_loss_G",
      "train_loss_G_fake", 
      'train_loss_mutation',  
      'test_loss_D', 
      'test_loss_G',
      'test_loss_G_fake',
      'test_loss_mutation',
      ]
    rows = []
    
    for epoch in range(EPOCHS):

        train_loss_D, train_loss_G, train_loss_G_fake, train_loss_mutation = train(mutation_object)

        test_loss_D, test_loss_G, test_loss_G_fake, test_loss_mutation = test(mutation_object)

        
        row = [
          epoch + 1,
          train_loss_D.numpy(), 
          train_loss_G.numpy(), 
          train_loss_G_fake.numpy(), 
          train_loss_mutation.numpy(), 
          test_loss_D.numpy(), 
          test_loss_G.numpy(), 
          test_loss_G_fake.numpy(), 
          test_loss_mutation.numpy()
          ]
        rows.append(row)


        print('Epoch [{:2d}:{:2d}]: '.format(epoch + 1, EPOCHS) 
        + 'Train loss_D: {:.2f}, Train loss_G: {:.2f}, Train loss_G_fake: {:.2f}, Train loss_mutation: {:.2f}'. format(
            train_loss_D,
            train_loss_G,
            train_loss_G_fake,
            train_loss_mutation
        ) 
        + ', Test loss_D: {:.2f}, Test loss_G: {:.2f}, Test loss_G_fake: {:.2f}, Test loss_mutation: {:.2f}'.format(
            test_loss_D,
            test_loss_G,
            test_loss_G_fake,
            test_loss_mutation
        )
        )
    
    training_time_seconds_float = time.time() - start_time
    training_time_seconds = int(training_time_seconds_float)

    print('Training time is : {} minutes and {} seconds: '.format(int(training_time_seconds/60), training_time_seconds%60))

    
    # Save Logs
    log_dir = "./logFiles/logFiles-" + str(mutation_object.number_of_trainings)

    df = pd.DataFrame(rows, columns=columns)
    csv_file_path = log_dir + "/runTrainingLog/GAN_training_losses_log_" + mutation_object.name + ".csv"
    df.to_csv(csv_file_path, index=False)

    
    with open(log_dir + '/timeLog/GAN_training_Time_log.csv', 'a', newline='') as timeLogcsvfile:
        time_log_csv_writer = csv.writer(timeLogcsvfile)
        time_log_csv_writer.writerow([mutation_object.name, training_time_seconds])
    
    
    return model_G, model_D



@tf.function
def train(mutation_object):
    n_train_batches = float(len(train_dataset))
    train_loss_D_sum = 0.0
    train_loss_G_sum = 0.0
    train_loss_G_fake_sum = 0.0
    train_loss_mutation_sum = 0.0
    
    for (images, labels) in train_dataset:
        with tf.GradientTape() as G_tape, tf.GradientTape() as D_tape:
            perturbation = model_G(images, training=True)
            p_images = perturbation + images
            p_images = tf.clip_by_value(p_images, 0, 1)

            output_D_real = model_D(images, training=True)
            output_D_fake = model_D(p_images, training=True)

            label_real = tf.ones_like(output_D_real)
            label_fake = tf.zeros_like(output_D_fake)

            # Discriminator Loss
            loss_D_real = criterion(label_real, output_D_real)
            loss_D_fake = criterion(label_fake, output_D_fake)

            loss_D = loss_D_real + loss_D_fake

            # Generator Fake Loss
            loss_G_fake = criterion(label_real, output_D_fake)

            
            # Mutation Loss
            loss_mutation = compute_loss_mutation_CE_ES(mutation_object, p_images, labels)
            

            # Generator Loss
            loss_G = 0.7*loss_G_fake + 0.3*loss_mutation


        # GAN Optimization
        gradients_of_generator = G_tape.gradient(loss_G, model_G.trainable_variables)
        gradients_of_discriminator = D_tape.gradient(loss_D, model_D.trainable_variables)

        generator_optimizer.apply_gradients(zip(gradients_of_generator, model_G.trainable_variables))
        discriminator_optimizer.apply_gradients(zip(gradients_of_discriminator, model_D.trainable_variables))


        # Train Log
        train_loss_D_sum += loss_D
        train_loss_G_sum += loss_G
        train_loss_G_fake_sum += loss_G_fake
        train_loss_mutation_sum += loss_mutation

    # Log
    train_loss_D = train_loss_D_sum/n_train_batches
    train_loss_G = train_loss_G_sum/n_train_batches
    train_loss_G_fake = train_loss_G_fake_sum / n_train_batches
    train_loss_mutation = train_loss_mutation_sum / n_train_batches

    return train_loss_D, train_loss_G, train_loss_G_fake, train_loss_mutation



@tf.function
def test(mutation_object):
    n_test_batches = float(len(test_dataset))
    test_loss_D_sum = 0.0
    test_loss_G_sum = 0.0
    test_loss_G_fake_sum = 0.0
    test_loss_mutation_sum = 0.0

    for (images, labels) in test_dataset:
        perturbation = model_G(images, training=True)
        p_images = perturbation + images
        p_images = tf.clip_by_value(p_images, 0, 1)

        output_D_real = model_D(images, training=True)
        output_D_fake = model_D(p_images, training=True)

        label_real = tf.ones_like(output_D_real)
        label_fake = tf.zeros_like(output_D_fake)

        # Discriminator Loss
        loss_D_real = criterion(label_real, output_D_real)
        loss_D_fake = criterion(label_fake, output_D_fake)

        loss_D = loss_D_real + loss_D_fake

        # Generator Fake Loss
        loss_G_fake = criterion(label_real, output_D_fake)

        # Mutation Loss
        loss_mutation = compute_loss_mutation_CE_ES(mutation_object, p_images, labels)

        # Generator Loss
        loss_G = 0.7*loss_G_fake + 0.3*loss_mutation


        # Test Log
        test_loss_D_sum += loss_D
        test_loss_G_sum += loss_G
        test_loss_G_fake_sum += loss_G_fake
        test_loss_mutation_sum += loss_mutation

    # Test Log
    test_loss_D = test_loss_D_sum/n_test_batches
    test_loss_G = test_loss_G_sum / n_test_batches
    test_loss_G_fake = test_loss_G_fake_sum / n_test_batches
    test_loss_mutation = test_loss_mutation_sum / n_test_batches


    return test_loss_D, test_loss_G, test_loss_G_fake, test_loss_mutation







