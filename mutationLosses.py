import tensorflow as tf 


# Effect Size
def compute_loss_mutation_ES(mutation, p_images, labels):
    data = [p_images, labels]
    
    effect_size = mutation.cohensdLoss(data)
    
    loss_ES = 10 / effect_size

    return loss_ES


# Cross Entropy
def compute_loss_mutation_CE(mutation, p_images, labels):
    data = [p_images, labels]
    
    original_loss_sum, mutated_loss_sum = mutation.calculateCELossesSum(data)

    # original_loss_list, mutated_loss_list = mutation.calculateCELosses(data)
    # original_loss_sum = sum(original_loss_list)
    # mutated_loss_sum = sum(mutated_loss_list)

    loss_CE = 10 * tf.math.divide_no_nan(original_loss_sum, mutated_loss_sum)
    
    return loss_CE


# Cross Entropy & Effect Size
def compute_loss_mutation_CE_ES(mutation, p_images, labels):
    data = [p_images, labels]
    
    original_loss_sum, mutated_loss_sum, effect_size = mutation.calculateCELossesSumPlusEffectSize(data)

    # original_loss_list, mutated_loss_list = mutation.calculateCELosses(data)
    # original_loss_sum = sum(original_loss_list)
    # mutated_loss_sum = sum(mutated_loss_list)
    # effect_size = mutation.cohensdLossList(original_loss_list, mutated_loss_list)

    loss_CE = 2* tf.math.divide_no_nan(original_loss_sum, mutated_loss_sum)
    loss_ES = 10 / effect_size
    
    return loss_CE + loss_ES


# Cross Entropy & Effect Size & P_Value
def compute_loss_mutation_CE_ES_PV(mutation, p_images, labels):
    data = [p_images, labels]

    original_loss_list, mutated_loss_list = mutation.calculateCELosses(data)
    original_loss_sum = sum(original_loss_list)
    mutated_loss_sum = sum(mutated_loss_list)
    p_value, effect_size = mutation.differentiable_pValue_effectSize(original_loss_list, mutated_loss_list)

    loss_CE = 2 * tf.math.divide_no_nan(original_loss_sum, mutated_loss_sum)
    loss_ES = 10 / effect_size
    loss_PV = 1 * p_value
    
    return (loss_CE + loss_ES + loss_PV)


