# 1.Abstract:

Plants and crops that are infected by pests have an impact on the country's agricultural production. Usually, farmers or professionals keep a close eye on the plants in order to discover and identify diseases. However, this procedure is frequently time-consuming, costly, and imprecise. Plant disease detection can be done by looking for a spot on the diseased plant's leaves. The goal of this paper is to create a Disease Recognition Model that is supported by leaf image classification. To detect plant diseases, we are utilizing image processing with a Convolution neural network (CNN). A convolutional neural network (CNN) is a form of artificial neural network that is specifically intended to process pixel input and is used in image recognition.

# 2.Introduction:

Farming is a very ancient way of obtaining food. It is an important source of income for people all over the world. No one survives in our world without food. Plants are important not only to humans but also to animals that depend on them for food, oxygen and other resources. Governments and experts have taken great strides to increase food production and have been successful in the real world. When the plant is infected, all the organisms in the environment are affected in some way. These diseases can affect all parts of the plant, including the stem, leaves and branches. Even the types of diseases that affect plants, such as bacterial and fungal diseases, can be different. Diseases affecting crops will depend on factors such as climate. Many people are food insecure. This is the result of insufficient crop production. Even severe climate change can affect plant growth. The nature of this situation is inevitable. Early detection of plant diseases can help prevent major crop losses. Farmers must use the right pesticides for their crops. Too many pesticides damage crops and fields. Getting specific instructions will help you avoid using harmful chemicals on your plants. The plant has been the focus of many scientists to help farmers and others involved in agriculture. The disease is easy to diagnose when seen with the naked eye. Diseases can be detected and treated early if farmers have adequate information and monitor their crops regularly. However, this stage only occurs when the disease is very severe or the crop is low. Then there is a difference. Farmers will benefit from the introduction of herbicides. The results obtained with this method are suitable for small and large crops. More importantly, the results are accurate and the disease can be detected in a very short time. This technology relies heavily on deep learning and neural networks. This study uses deep convolutional neural networks to identify diseased and healthy leaves and identify pathogens in diseased plants. The CNN model is designed to work on both healthy and diseased leaves; The image is used to train the model and output is determined from the input pages.


# 3.Literature Review:

K. Muthukannan and colleagues discovered leaf diseases and used various machine learning algorithms to classify them as leaf diseases. LVQ - Learning Vector Quantization, FFNN - Feedforward Neural Network and RBFN - Radial Basis Function Network are used to detect leaf diseases by analysing shape and texture data collected from disease images. The simulations show that the proposed system is feasible. With the support of this project, technology based on machine learning can be developed to improve crop quality in the Indian economy. [1]

Malvika Ranjan and colleagues' research on leaf spot began with photographic images. Get colour data (such as HSV features) from the segmentation results and then train an artificial neural network (ANN) to select the best results that can distinguish healthy samples from bacteria. This study presents a method for early and reliable identification of cotton diseases using a combination of image data processing and neural networks. [2]

Syafiqah Ishakais and colleagues' study of leaf disease classification uses neural networks designed to extract and analyze information from leaf images to identify leaves of healthy trees or diseases of medicinal plants using imaging techniques. Contrast correction, segmentation and feature extraction algorithms are adopted from the image processing system to extract images and obtain information. An artificial neural network was used to analyze the experimental results. The network architecture used to classify healthy or unhealthy leaves is a multilayer feedforward neural network consisting of a multilayer perceptron and a radial basis function RBF. The results of the experiment show that the RBF network outperforms the MLP network. [3]

Srdjan Sladojevic and colleagues introduced deep neural network support for crop disease recognition by classifying plant images; This is a new method to create a plant disease toilet based on crop planting image and deep connection. Adopted methods and new training methods provide fast and easy development in practice. With the ability to identify crops from their surroundings, the design can identify 13 types of disease in healthy leaves. All procedures required for the use of this disease model are described throughout this study, starting with the collection of images to generate data analysed by agronomists. Caffe is a deep learning framework developed by the Berkeley Vision and Learning Center to perform CNN deep training. [4]

Modelling conflicting networks for CNN and classification of plant diseases. Others, such as Emanuel Cortes, have developed deep neural networks and semi-supervised algorithms to distinguish 57 different crop species and disease states using published data on 86,147 images of diseased plants and health. rs-net is a complete test of anonymous data. With 1e-5 detection rate, it can achieve more than 80% in less than 5 training times. [5]

Using Neural Network Models for Plant Disease Detection and Treatment Konstantinos P. Ferentinos and colleagues developed a CNN model for the recognition and diagnosis of crop diseases using  leaf images of healthy plants and disease exists. The model was trained using a publicly available dataset of 87,848 images of 25 plant species with 58 different classes of [city, disease] pairs, including intact plants. Many designs are designed, the most successful achieve a 99.53% success rate.The performance of this model makes it a useful or early detection tool. [6]

Real-time detection and detection of tomato plant pests and diseases based on deep learning Alvaro Fuentes and colleagues studied three types of detection: faster regional CNN (Faster R-CNN), regional convolutional neural network (R-FCN), and Functional Multibox Detector ( SSD), all of which are referred to in this paper as "deep learning meta-architectures". We include all parts of the meta-architecture (ResNet) using "deep objects" such as VGG meshes and relics. We demonstrate the effectiveness of deep morphological and feature extractors and  also propose a method for local and global class registration and  extraction results to improve accuracy and reduce negativity during training. We train and test our system end-to-end on our extensive database of tomatoes and diseases, which contains complex images of pests and diseases, including many different and distinct differences in plants such as disease and location. [7]

In 2019, Sharath DM and colleagues developed a wilt disease detection system for pomegranate plants that uses different characteristics such as color, mean, homogeneity, standard deviation, variance, correlation, entropy, and flowers. Authors use segmentation for relevant segmentation in images. Use the Canny edge detector to extract the edges of the image. Successful authors have created a system that can predict the level of  fruit. [8]

# 4.Proposed System
We develop a neural network model for image classification. The model will be sent to the Android app to identify the leaf disease in real time with the Android phone camera. The identification and classification process in Fig 1

![](https://github.com/tejeshtatapudi/PlantleafdetectionusingML/blob/main/wiki_images/f1.png) 

Fig 1 Block Diagram Of Proposed System

1.	The first step is to gather information. We use extensive Plant Village data. This document was published by crowd AI.
2.	Pre-processing and augmentation of data collection is done using Keras' pre-processing and image data generator APIs.
3.	Build a CNN (Convolutional Neural Network) model (Vgg-19 architecture) for classification of various diseases.
4.	The design will be exported to an Android application with the help of TensorFlow lite.

# 5.CONVOLUTIONAL NEURAL NETWORK ARCHITECTURE (VGG-19)

![](https://github.com/tejeshtatapudi/PlantleafdetectionusingML/blob/main/wiki_images/f2.png) 

Fig 2 CNN Architecture

Convolutional neural networks have three layers: 
•	The convolutional layer
•	The pooling layer
•	All layers. Figure 2 shows all layers.

## 5.1 Convolution Layer
Convolutional layer: Create a functional map by scanning the image several pixels at once with filters. Figure 3 shows the inner workings of the convolution process.

![](https://github.com/tejeshtatapudi/PlantleafdetectionusingML/blob/main/wiki_images/f3.png) 

Fig 3 Convolutional Layer

## 5.2 Pooling Layer
Pooling tiers: reduce the amount of data generated by convolutional tiers for more storage. Figure 4 shows the inner workings of this layer.

![](https://github.com/tejeshtatapudi/PlantleafdetectionusingML/blob/main/wiki_images/f4.png) 

Fig 4 Pooling Layer

## 5.3 Fully Connected Layer
Fully connected input layer- the output of the previous layer is "flattened" and converted into a vector that is used as the input of the next stage.  
The first fully connected layer- add weight to the feature analysis input to correctly predict the tag.   
Fully connected output layer- gives the result of each label.   Figure 5 shows the inner workings of the fully connected system.

![](https://github.com/tejeshtatapudi/PlantleafdetectionusingML/blob/main/wiki_images/f5.png)

Fig 5. Fully Connected Layer
VGG19 is a sophisticated CNN with pre-trained methods and understanding how images are interpreted in terms of form, color and pattern. VGG19 is a deep neural network that learns millions of images for complex classification problems.
 
![](https://github.com/tejeshtatapudi/PlantleafdetectionusingML/blob/main/wiki_images/f6.png)

Fig. 6. vgg-19

# 6.Result:
Early implementation achieved 95.6% accuracy when training the model 50 times. Figure 7 shows the visualization of training and validation results. The results of identifying and identifying strawberry plants are shown in Figure 8. On the left is a healthy leaf and on the right is a diseased plant. The diagnostic and diagnostic results of  potato plants are shown in Figure 9. Healthy leaves on the left and diseased plants on the right.

![](https://github.com/tejeshtatapudi/PlantleafdetectionusingML/blob/main/wiki_images/final.png)

 
# 7.Conclusion and Future Work:
We complete the disease classification system for plant leaf diseases. Develop deep learning models that can be used for automatic detection and classification of leaf diseases. Tomato, strawberry, soybean, raspberry, potato, corn, bell pepper, peach, orange, grape, cherry, blueberry, apple are 13 kinds of ready samples tested. 38 plant classes were identified from this study. We're done using Keras' image data generator API. From that, we can get the job done. We can also build the vgg-19 model, which is an advanced model, and train the model to make predictions using the data. The predictions our model makes are almost precise. We have completed this model on Android app and are trying to increase the accuracy of the android app as well as the model.


# 8.References:
[1]. M.Nagaraju and C. Priyanka. “Systematic Review of Deep Learning Techniques in Plant Disease Detection”, International Journal of Systems Assurance Engineering and Management. Vol. 11, no.3, pp. 547–560, 2020. 
[2]. S. Kaur, P. Shreelekha and G. Shivani. “Plants Disease Identification and Classification Through Leaf Images: A Survey”, Archives of Computational Methods in Engineering. Vol. 26, No.2, pp. 507–530, 2019. 
[3]. TU. Rehman, M. Md Sultan, K. Young Chang, J. Jian and J. Shin. “Current and Future Applications of Statistical Machine Learning Algorithms for Agricultural Machine Vision Systems”, Computers and Electronics in Agriculture. Vol.156, pp.585–605, 2019. 
[4]. HS. Muhammad, P. Johan and MA. Khalid. “Plant Disease Detection and Classification by Deep Learning”, Plants. Vol. 8,No.468, pp.1-22, 2019. 
[5]. A. Kamilaris, X. Francesc, and Prenafeta-Boldú. “Deep Learning in Agriculture: A Survey”, Computers and Electronics in Agriculture. Vol. 147, pp. 70–90, 2018. 
[6]. G. Dhingra, V. Kumar, and HD. Joshi. “Study of Digital Image Processing Techniques for Leaf Disease Detection and Classification”, Multimedia Tools and Applications. Vol. 77, No.15, 2018. 
[7]. K. Singh, S. Kumar and P. Kaur. “Support vector machine classifier based detection of fungal rust disease in Pea Plant (Pisamsativam)”, International Journal of Information Technology. 2018. 
[8]. V. Singh and AK. Misra. “Detection of plant leaf diseases using image segmentation and soft computing techniques”, Information Processing Agriculture. Vol. 4, No.1,pp. 41–49, 2017. 
[9]. S. Kaur, S. Pandey and S. Goel. “Semi-automatic leaf disease detection and classification system for soybean culture”, IET Image Processing. Vol. 12, No. 6, pp.1038–1048, 2018. 
[10]. P. Kaur, HS. Pannu and AK. Malhi. “Plant disease recognition using fractional-order Zernike moments and SVM classifier”, Neural Computing and Application. 2019. 

