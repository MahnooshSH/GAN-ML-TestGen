import tensorflow as tf
import tensorflow_datasets as tfds


def normalize_mnist_dataset(images, labels):
    # Normalize the images to [0, 1] ,  `uint8` -> `float32
    images = tf.cast(images, tf.float32) / 255.  # Normalize the images to [0, 1]
    return images, labels


def mnist_train_dataset(batch_size):
    ds_train = tfds.load(
        'mnist',
        split='train',
        shuffle_files=True,
        as_supervised=True,
    )

    buffer_size = ds_train.cardinality()

    ds_train = ds_train.map(normalize_mnist_dataset, num_parallel_calls=tf.data.AUTOTUNE)
    ds_train = ds_train.cache()
    ds_train = ds_train.shuffle(buffer_size)
    ds_train = ds_train.batch(batch_size)
    ds_train = ds_train.prefetch(tf.data.AUTOTUNE)

    return ds_train


def mnist_test_dataset(batch_size):
    ds_test = tfds.load(
        'mnist',
        split='test',
        shuffle_files=True,
        as_supervised=True,
    )

    ds_test = ds_test.map(
        normalize_mnist_dataset, num_parallel_calls=tf.data.AUTOTUNE)
    ds_test = ds_test.batch(batch_size)
    ds_test = ds_test.cache()
    ds_test = ds_test.prefetch(tf.data.AUTOTUNE)

    return ds_test



def mnist_dataset_from_split(split, batch_size, shuffle=True):
    ds = tfds.load(
        'mnist',
        split = split,
        shuffle_files=True,
        as_supervised=True,
    )

    ds = ds.map(
        normalize_mnist_dataset, num_parallel_calls=tf.data.AUTOTUNE)
    


    ds = ds.batch(batch_size)
    ds = ds.cache()
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds
