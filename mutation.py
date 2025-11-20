import tensorflow as tf
import glob
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
import statsmodels.api as sm
from scipy.stats import wilcoxon
from scipy.stats import ttest_ind
from patsy import dmatrices
from math import sqrt
from statsmodels.tools.sm_exceptions import PerfectSeparationError
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning
import tensorflow_probability as tfp

import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", category=PerfectSeparationWarning)



class Mutation:
    def __init__(self, name, number_of_trainings, configuration, path_of_original_models, path_of_mutated_models):
        self.name = name
        self.number_of_trainings = number_of_trainings
        self.configuration = configuration
        self.path_of_original_models = path_of_original_models
        self.path_of_mutated_models = path_of_mutated_models
        self.original_models = self.__loadOriginalModels()
        self.mutated_models = self.__loadMutatedModels()

    def __getPrefixOriginalModelName(self):
        return 'mnist_original'

    def __getPrefixMutatedModelName(self):
        return 'mnist_' + self.name

    def __loadOriginalModels(self):
        path = self.path_of_original_models + '/' + self.__getPrefixOriginalModelName() + '*.h5'
        originalh5Files = glob.glob(path)
        original_models = []
        for originalh5File in originalh5Files[:self.number_of_trainings]:
            original_models.append(tf.keras.models.load_model(originalh5File))

        return original_models

    def __loadMutatedModels(self):
        path = self.path_of_mutated_models + '/' + self.__getPrefixMutatedModelName() + '*.h5'
        mutatedh5Files = glob.glob(path)
        mutated_models = []
        for mutatedh5File in mutatedh5Files[:self.number_of_trainings]:
            mutated_models.append(tf.keras.models.load_model(mutatedh5File))

        return mutated_models


    def calculateOutputs(self, data):
        x, _ = data

        original_output_list = []
        mutated_output_list = []

        for original_model in self.original_models:
            original_output_list.append(original_model(x))

        for mutated_model in self.mutated_models:
            mutated_output_list.append(mutated_model(x))

        return original_output_list, mutated_output_list


    def calculateCELosses(self, data):
        x, y = data
        y_true = tf.one_hot(indices=y, depth=10)
        criterian = tf.keras.losses.CategoricalCrossentropy(from_logits=False)

        original_loss_list = []
        mutated_loss_list = []

        for original_model in self.original_models:
            original_out = original_model(x)
            original_loss_list.append(criterian(y_true, original_out))

        for mutated_model in self.mutated_models:
            mutated_out = mutated_model(x)
            mutated_loss_list.append(criterian(y_true, mutated_out))

        return original_loss_list, mutated_loss_list


    def calculateCELossesSum(self, data):
        x, y = data
        y_true = tf.one_hot(indices=y, depth=10)
        criterian = tf.keras.losses.CategoricalCrossentropy(from_logits=False)

        original_loss_sum = 0.0
        mutated_loss_sum = 0.0

        for original_model in self.original_models:
            original_out = original_model(x)
            original_loss_sum += criterian(y_true, original_out)

        for mutated_model in self.mutated_models:
            mutated_out = mutated_model(x)
            mutated_loss_sum += criterian(y_true, mutated_out)

        return original_loss_sum, mutated_loss_sum


    @tf.autograph.experimental.do_not_convert
    def calculateCELossesSumPlusEffectSize(self, data):
        x, y = data
        y_true = tf.one_hot(indices=y, depth=10)
        criterian = tf.keras.losses.CategoricalCrossentropy(from_logits=False)

        original_loss_list = []
        mutated_loss_list = []
        original_loss_sum = 0.0
        mutated_loss_sum = 0.0

        for original_model in self.original_models:
            original_out = original_model(x)
            original_loss = criterian(y_true, original_out)
            original_loss_list.append(original_loss)
            original_loss_sum += original_loss

        for mutated_model in self.mutated_models:
            mutated_out = mutated_model(x)
            mutated_loss = criterian(y_true, mutated_out)
            mutated_loss_list.append(mutated_loss)
            mutated_loss_sum += mutated_loss

        effect_size = self.__differentiable_cohensd(original_loss_list, mutated_loss_list)

        return original_loss_sum, mutated_loss_sum, effect_size
    
    
    def calculatePredictions(self, data):
        x, _ = data

        original_pred_list = []
        mutated_pred_list = []

        for original_model in self.original_models:
            original_output = original_model(x)

            original_pred = tf.math.argmax(original_model(x), axis=1)

            original_pred_list.append(original_pred)

        for mutated_model in self.mutated_models:
            mutated_output = mutated_model(x)

            mutated_pred = tf.math.argmax(mutated_model(x), axis=1)

            mutated_pred_list.append(mutated_pred)

        return original_pred_list, mutated_pred_list


    def calculateAccuracies(self, data):
        x, y = data

        original_accuracy_list = []
        mutated_accuracy_list = []

        for original_model in self.original_models:
            original_pred = tf.math.argmax(original_model(x), axis=1)
            original_equality = tf.math.equal(original_pred, y)
            original_accuracy = tf.math.reduce_mean(tf.cast(original_equality, tf.float32))

            original_accuracy_list.append(original_accuracy)
        
        
        for mutated_model in self.mutated_models:
            mutated_pred = tf.math.argmax(mutated_model(x), axis=1)
            mutated_equality = tf.math.equal(mutated_pred, y)
            mutated_accuracy = tf.math.reduce_mean(tf.cast(mutated_equality, tf.float32))

            mutated_accuracy_list.append(mutated_accuracy)

        return original_accuracy_list, mutated_accuracy_list


    def calculateAccuraciesOfDataset(self, dataset):
        original_accuracy_list = []
        mutated_accuracy_list = []

        for original_model in self.original_models:
            original_equality_concat = tf.constant([], dtype=tf.bool)
            for (x, y) in dataset:
                original_pred = tf.math.argmax(original_model(x), axis=1)
                original_equality = tf.math.equal(original_pred, y)
                original_equality_concat = tf.concat([original_equality_concat, original_equality], axis=0)
            
            original_accuracy = tf.math.reduce_mean(tf.cast(original_equality_concat, tf.float32))
            original_accuracy_list.append(original_accuracy)
        
        
        for mutated_model in self.mutated_models:
            mutated_equality_concat = tf.constant([], dtype=tf.bool)
            for (x, y) in dataset:
                mutated_pred = tf.math.argmax(mutated_model(x), axis=1)
                mutated_equality = tf.math.equal(mutated_pred, y)
                mutated_equality_concat = tf.concat([mutated_equality_concat, mutated_equality], axis=0)
            
            mutated_accuracy = tf.math.reduce_mean(tf.cast(mutated_equality_concat, tf.float32))
            mutated_accuracy_list.append(mutated_accuracy)

        return original_accuracy_list, mutated_accuracy_list



    def __cohensd(self, original_list, mutated_list):
        numerator = (tf.math.reduce_mean(original_list) - tf.math.reduce_mean(mutated_list))
        denominator = np.sqrt((np.std(original_list, ddof=1) ** 2 + np.std(mutated_list, ddof=1) ** 2) / 2)

        cohens_d = tf.math.divide_no_nan(numerator, denominator)
        
        return abs(cohens_d)
    

    def __differentiable_cohensd(self, original_list, mutated_list):
        numerator = (tf.math.reduce_mean(original_list) - tf.math.reduce_mean(mutated_list))
        denominator = (tf.math.sqrt((tf.math.reduce_std(original_list) ** 2 + tf.math.reduce_std(mutated_list) ** 2) / 2))

        cohens_d = tf.math.divide_no_nan(numerator, denominator)
        
        return abs(cohens_d)


    @tf.autograph.experimental.do_not_convert
    def cohensdLoss(self, data):
        original_loss_list, mutated_loss_list = self.calculateCELosses(data)
        
        return self.__differentiable_cohensd(original_loss_list, mutated_loss_list)

    
    @tf.autograph.experimental.do_not_convert
    def cohensdLossList(self, original_loss_list, mutated_loss_list):
        
        return self.__differentiable_cohensd(original_loss_list, mutated_loss_list)


    def __pValue(self, original_list, mutated_list, pvalue_type='glm'):

        if (pvalue_type == 'ttest'):
            p_value = self.__ttest_pValue(original_list, mutated_list)

        elif (pvalue_type == 'glm'):
            p_value = self. __glm_pValue(original_list, mutated_list)

        return p_value


    def __ttest_pValue(self, original_list, mutated_list):
        # original_list, mutated_list = self.calculateAccuracies(data)
        _, p_value = ttest_ind(original_list, mutated_list)
        return p_value


    def __glm_pValue(self, original_list, mutated_list):
        # original_list, mutated_list = self.calculateAccuracies(data)
        data = np.concatenate([original_list, mutated_list])
        indicator = np.concatenate([np.zeros(len(original_list)), np.ones(len(mutated_list))])

        X = sm.add_constant(indicator)

        glm_model = sm.GLM(data, X, family=sm.families.Gaussian())
        glm_results = glm_model.fit()

        p_value = glm_results.pvalues[1]

        return p_value
    

    def __differentiable_pValue(self, original_list, mutated_list):
        sample1 = tf.convert_to_tensor(original_list, dtype=tf.float32)
        sample2 = tf.convert_to_tensor(mutated_list, dtype=tf.float32)
        
        mean1 = tf.reduce_mean(sample1)
        mean2 = tf.reduce_mean(sample2)
        
        var1 = tf.reduce_mean(tf.square(sample1 - mean1))
        var2 = tf.reduce_mean(tf.square(sample2 - mean2))
        
        n1 = tf.cast(tf.shape(sample1)[0], tf.float32)  # Cast to float32
        n2 = tf.cast(tf.shape(sample2)[0], tf.float32)  # Cast to float32
        
        pooled_var = (((n1 - 1) * var1) + ((n2 - 1) * var2)) / (n1 + n2 - 2)
        
        t_stat = tf.abs((mean1 - mean2) / tf.sqrt(pooled_var * ((1 / n1) + (1 / n2))))
        
        dof = n1 + n2 - 2
        
        # Initialize the StudentT distribution with degrees of freedom
        dist = tfp.distributions.StudentT(dof, loc=0, scale=1)
        
        # Compute the p-value using the survival function of the distribution
        p_value = 2 * (1 - dist.cdf(t_stat))
        
        return p_value


    @tf.autograph.experimental.do_not_convert
    def differentiable_pValue_effectSize(self, original_loss_list, mutated_loss_list):
        p_value = self.__differentiable_pValue(original_loss_list, mutated_loss_list)
        effect_size = self.__differentiable_cohensd(original_loss_list, mutated_loss_list)

        return p_value, effect_size
    

    def cohensd(self, data , metric='acc'):
        if (metric =='loss'):
            original_list, mutated_list = self.calculateCELosses(data)
        else:
            original_list, mutated_list = self.calculateAccuracies(data)
        
        return self.__cohensd(original_list, mutated_list)


    def pValue(self, data, pvalue_type='glm', metric='acc'):
        if (metric =='loss'):
            original_list, mutated_list = self.calculateCELosses(data)
        else:
            original_list, mutated_list = self.calculateAccuracies(data)
        
        return self.__pValue(original_list, mutated_list, pvalue_type)



    def statsTestOfDataset(self, dataset, pvalue_type='glm'):
        original_accuracy_list, mutated_accuracy_list = self.calculateAccuraciesOfDataset(dataset)
        p_value = self.__pValue(original_accuracy_list, mutated_accuracy_list, pvalue_type)
        cohensd = self.__cohensd(original_accuracy_list, mutated_accuracy_list)
        return p_value, cohensd


    def statsTestPlusAccListsOfDataset(self, dataset, pvalue_type='glm'):
        original_accuracy_list, mutated_accuracy_list = self.calculateAccuraciesOfDataset(dataset)
        p_value = self.__pValue(original_accuracy_list, mutated_accuracy_list, pvalue_type)
        cohensd = self.__cohensd(original_accuracy_list, mutated_accuracy_list)
        return p_value, cohensd, original_accuracy_list, mutated_accuracy_list


    def checkKillabilityOfDataset(self, dataset, pvalue_type='glm'):
        original_accuracy_list, mutated_accuracy_list = self.calculateAccuraciesOfDataset(dataset)
        p_value = self.__pValue(original_accuracy_list, mutated_accuracy_list, pvalue_type)
        cohensd = self.__cohensd(original_accuracy_list, mutated_accuracy_list)
        is_killed = (p_value < 0.05 and cohensd >= 0.5)
        return is_killed, p_value, cohensd


