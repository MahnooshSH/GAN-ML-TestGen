import tensorflow as tf


class Discriminator(tf.keras.Model):
    def __init__(self, filters=8, kernel_size=4):
        super(Discriminator, self).__init__()

        self.D_Layers = tf.keras.Sequential()
        self.D_Layers.add(tf.keras.layers.ZeroPadding2D(padding=(1, 1)))
        self.D_Layers.add(tf.keras.layers.Conv2D(filters=filters, kernel_size=kernel_size, strides=2, padding='valid'))
        self.D_Layers.add(tf.keras.layers.LeakyReLU(alpha=0.2))

        self.D_Layers.add(tf.keras.layers.ZeroPadding2D(padding=(1, 1)))
        self.D_Layers.add(tf.keras.layers.Conv2D(filters=2*filters, kernel_size=kernel_size, strides=2, padding='valid'))
        self.D_Layers.add(tf.keras.layers.BatchNormalization())
        self.D_Layers.add(tf.keras.layers.LeakyReLU(alpha=0.2))

        self.D_Layers.add(tf.keras.layers.ZeroPadding2D(padding=(1, 1)))
        self.D_Layers.add(tf.keras.layers.Conv2D(filters=2*2*filters, kernel_size=kernel_size, strides=2, padding='valid'))
        self.D_Layers.add(tf.keras.layers.BatchNormalization())
        self.D_Layers.add(tf.keras.layers.LeakyReLU(alpha=0.2))

        self.D_Layers.add(tf.keras.layers.Conv2D(filters=1, kernel_size=3, strides=1, padding='valid'))

    @tf.function
    def call(self, x):
        x = self.D_Layers(x)
        x = tf.keras.activations.sigmoid(x)
        return tf.squeeze(x)

