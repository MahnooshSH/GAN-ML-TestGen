


mutation_operator_names = [
    'add_noise',
    'add_weights_regularisation',
    'change_activation_function',
    'change_batch_size',
    'change_dropout_rate',
    'change_epochs',
    'change_label',
    'change_learning_rate',
    'change_loss_function',
    'change_optimisation_function',
    'change_weights_initialisation',
    'delete_training_data',
    'disable_batching',
    'make_output_classes_overlap',
    'remove_activation_function',
    'remove_bias',
    'remove_validation_set',
    'unbalance_train_data',
]


mnist_mutation_properties = {
    'add_noise': {
        'file_name_prefix': 'add_noise_mutated0_MP_',
        'configurations': [
            25.0, 31.25, 34.38, 37.5, 40.62, 43.75, 46.88, 50.0, 56.25, 59.38, 
            62.5, 68.75, 71.88, 75.0, 87.5, 90.62, 93.75, 96.88, 100
        ],
        'search_type': 'binary',
        'lower_bound': 0,
        'upper_bound': 100,
    },

    'add_weights_regularisation': {
        'file_name_prefix': 'add_weights_regularisation_mutated0_MP_',
        'configurations': ['l1_0', 'l2_0', 'l1_l2'],
        'search_type': 'exhaustive',
    },

    'change_activation_function': {
        'file_name_prefix': 'change_activation_function_mutated0_MP_',
        'configurations': [
            'elu', 'exponential', 'hard_sigmoid', 'linear', 'relu', 'selu', 
            'sigmoid', 'softmax', 'softplus', 'softsign', 'tanh'
        ],
        'search_type': 'exhaustive',
    },

    'change_batch_size': {
        'file_name_prefix': 'change_batch_size_mutated0_MP_',
        'configurations': [32, 64, 256, 512],
        'search_type': 'exhaustive',
        # 'lower_bound': 0,
        # 'upper_bound': 0,
    },

    'change_dropout_rate': {
        'file_name_prefix': 'change_dropout_rate_mutated0_MP_',
        'configurations': [
            '0.125_0.125_3', '0.125_0.125_6', '0.25_0.25_3', '0.25_0.25_6', 
            '0.75_0.75_3', '0.75_0.75_6', '1.0_1.0_3',  '1.0_1.0_6'
        ],
        'search_type': 'exhaustive',
    },

    'change_epochs': {
        'file_name_prefix': 'change_epochs_mutated0_MP_',
        'configurations': [11, 10, 9, 8, 7, 6, 1],
        'search_type': 'binary',
        'lower_bound': 12,
        'upper_bound': 1,
    },

    'change_label': {
        'file_name_prefix': 'change_label_mutated0_MP_',
        'configurations': [
            3.12, 6.25, 9.38, 12.5, 15.62, 18.75, 25.0, 28.12, 31.25, 37.5, 43.75, 46.88, 
            50.0, 56.25, 59.38, 62.5, 75.0, 78.12, 81.25, 84.38, 87.5, 93.75, 100
        ],
        'search_type': 'binary',
        'lower_bound': 0,
        'upper_bound': 100,
    },

    'change_learning_rate': {
        'file_name_prefix': 'change_learning_rate_mutated0_MP_False_',
        'configurations': [
            0.938, 0.88, 0.875, 0.812, 0.81, 0.75, 0.69, 0.688, 0.625, 0.62, 0.562, 
            0.56, 0.5, 0.438, 0.376, 0.314, 0.251, 0.189, 0.126, 0.064, 0.001
        ],
        'search_type': 'binary',
        'lower_bound': 1.0,
        'upper_bound': 0.001,
    },

    'change_loss_function': {
        'file_name_prefix': 'change_loss_function_mutated0_MP_',
        'configurations': [
            'binary_crossentropy', 'categorical_crossentropy', 'categorical_hinge', 
            'hinge', 'huber_loss', 'kullback_leibler_divergence', 'logcosh', 
            'mean_absolute_error', 'mean_absolute_percentage_error', 'mean_squared_error', 
            'mean_squared_logarithmic_error', 'poisson', 'sparse_categorical_crossentropy', 
            'squared_hinge'
        ],
        'search_type': 'exhaustive',
    },

    'change_optimisation_function': {
        'file_name_prefix': 'change_optimisation_function_mutated0_MP_',
        'configurations': ['adagrad', 'adam', 'adamax', 'nadam', 'rmsprop', 'sgd'],
        'search_type': 'exhaustive',
    },

    'change_weights_initialisation': {
        'file_name_prefix': 'change_weights_initialisation_mutated0_MP_',
        'configurations': [
            'constant_0', 'glorot_normal_0', 'glorot_uniform_0', 'he_normal_0', 'he_uniform_0', 
            'lecun_normal_0', 'lecun_uniform_0', 'ones_0', 'orthogonal_0', 'random_normal_0', 
            'random_uniform_0', 'truncated_normal_0', 'zeros_0', 'zeros_1'
        ],
        'search_type': 'exhaustive',
    },

    'delete_training_data': {
        'file_name_prefix': 'delete_training_data_mutated0_MP_',
        'configurations': [
            3.1, 6.19, 9.29, 12.38, 15.48, 18.57, 21.66, 24.75, 27.84, 30.93, 34.02, 
            37.12, 40.22, 43.31, 46.41, 49.5, 52.59, 55.69, 58.78, 61.88, 64.97, 
            68.06, 71.16, 74.25, 77.34, 80.44, 83.53, 86.62, 89.72, 92.81, 99
        ],
        'search_type': 'binary',
        'lower_bound': 0,
        'upper_bound': 99,
    },

    'disable_batching': {
        'file_name_prefix': 'disable_batching_mutated0_MP',
        'configurations': ['_'],
        'search_type': 'disable_batching',
    },

    'make_output_classes_overlap': {
        'file_name_prefix': 'make_output_classes_overlap_mutated0_MP_',
        'configurations': [
            12.5, 18.75, 21.88, 25.0, 50.0, 87.5, 93.75, 96.88, 100
        ],
        'search_type': 'binary',
        'lower_bound': 0,
        'upper_bound': 100,
    },

    'remove_activation_function': {
        'file_name_prefix': 'remove_activation_function_mutated0_MP_',
        'configurations': [0, 1, 5, 7],
        'search_type': 'exhaustive',
        # 'lower_bound': 0,
        # 'upper_bound': 0,
    },

    'remove_bias': {
        'file_name_prefix': 'remove_bias_mutated0_MP_',
        'configurations': [0, 1, 5, 7],
        'search_type': 'exhaustive',
        # 'lower_bound': 0,
        # 'upper_bound': 0,
    },

    'remove_validation_set': {
        'file_name_prefix': 'remove_validation_set_mutated0_MP',
        'configurations': ['_'],
        'search_type': 'exhaustive',
    },

    'unbalance_train_data': {
        'file_name_prefix': 'unbalance_train_data_mutated0_MP_',
        'configurations': [
            6.25, 9.38, 12.5, 18.75, 21.88, 25.0, 31.25, 34.38, 37.5, 43.75, 
            46.88, 50.0, 62.5, 68.75, 71.88, 75.0, 78.12, 81.25, 84.38, 87.5, 
            90.62, 93.75, 96.88, 100
        ],
        'search_type': 'binary',
        'lower_bound': 0,
        'upper_bound': 100,
    },

}




