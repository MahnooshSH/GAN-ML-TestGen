import tensorflow as tf


class Generator(tf.keras.Model):
    def __init__(self, training=True, filters=8, kernel_size=3):
        super(Generator, self).__init__()

        self.encoder1 = EnConv(filters=filters, kernel_size=kernel_size, strides=1)
        self.encoder2 = EnConv(filters=2*filters, kernel_size=kernel_size, strides=2)
        self.encoder3 = EnConv(filters=2*2*filters, kernel_size=kernel_size, strides=2)

        self.bottleNeck1 = ResidualBlock(filters=2*2*filters, kernel_size=kernel_size, strides=1, training=training)
        self.bottleNeck2 = ResidualBlock(filters=2*2*filters, kernel_size=kernel_size, strides=1, training=training)
        self.bottleNeck3 = ResidualBlock(filters=2*2*filters, kernel_size=kernel_size, strides=1, training=training)
        self.bottleNeck4 = ResidualBlock(filters=2*2*filters, kernel_size=kernel_size, strides=1, training=training)

        self.decoder1 = DeConv(filters=2*filters, kernel_size=kernel_size, strides=2)
        self.decoder2 = DeConv(filters=filters, kernel_size=kernel_size, strides=2)
        self.decoder3 = tf.keras.layers.Conv2DTranspose(
            filters=1,
            kernel_size=2*kernel_size,
            strides=1,
            padding='valid',
            use_bias=False
        )

    @tf.function
    def call(self, x):
        x = self.encoder1(x)
        x = self.encoder2(x)
        x = self.encoder3(x)
        x = self.bottleNeck1(x)
        x = self.bottleNeck2(x)
        x = self.bottleNeck3(x)
        x = self.bottleNeck4(x)
        x = self.decoder1(x)
        x = self.decoder2(x)
        x = self.decoder3(x)
        x = tf.keras.activations.tanh(x)
        return x


class EnConv(tf.Module):
    def __init__(self, filters, kernel_size, strides):
        super(EnConv, self).__init__()

        self.layers = tf.keras.Sequential()
        self.layers.add(tf.keras.layers.Conv2D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding='valid'
        ))
        self.layers.add(tf.keras.layers.BatchNormalization())
        self.layers.add(tf.keras.layers.ReLU())

    @tf.function
    def __call__(self, x):
        return self.layers(x)


class DeConv(tf.Module):
    def __init__(self, filters, kernel_size, strides):
        super(DeConv, self).__init__()

        self.layers = tf.keras.Sequential()
        self.layers.add(tf.keras.layers.Conv2DTranspose(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding='valid',
            use_bias=False
        ))
        self.layers.add(tf.keras.layers.BatchNormalization())
        self.layers.add(tf.keras.layers.ReLU())

    @tf.function
    def __call__(self, x):
        return self.layers(x)


class ResidualBlock(tf.Module):
    def __init__(self, filters, kernel_size, strides, training):
        super(ResidualBlock, self).__init__()

        self.training = training

        self.padding = tf.keras.layers.ZeroPadding2D(padding=(1, 1))
        self.conv = tf.keras.layers.Conv2D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding='valid'
        )
        self.norm = tf.keras.layers.BatchNormalization()
        self.ReLU = tf.keras.layers.ReLU()

    @tf.function
    def __call__(self, x):
        y = x
        y = self.padding(y)
        y = self.conv(y)
        y = self.norm(y, training=self.training)
        y = self.ReLU(y)
        y = self.padding(y)
        y = self.conv(y)
        y = self.norm(y, training=self.training)
        return x + y
