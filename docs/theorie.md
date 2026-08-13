# Définition

Les réseaux de neurones (également appelés réseau de neurones artificiels ou ANN) sont des systèmes adaptatifs qui apprennent en utilisant des nœuds ou des neurones interconnectés au sein d'une construction en couches, semblable à celle d'un cerveau. Un réseau de neurones peut apprendre à partir de données ; il peut donc être entraîné à reconnaître des patterns, classer des données et prévoir des événements futurs.

# Fonctionnement 

Pour étudier le fonctionnement d'un réseau nous allons utiliser le data set MNIST qui est un ensemble de 60 000 images de 28 pixels par 28 pixels qui représente un chiffre de 0 à 9. L'objectif ici est donc d'entrainer un réseau pour qu'il puisse reconnaître le chiffre sur l'image.

![Donnée type du data set](assets/MNIST.png)
## Le Neurone 

Qu'est ce qu'un neurone ? Et bien c'est simplement une composition d'une certaine fonction par une fonction affine qui est composée d'autant de **poids** que de variables qu'elle prend en entrée ainsi que d'un biais.

![Donnée type du data set](assets/schema_neurone_unique.png)

Par exemple le neurone ci dessus prend en entrée trois variables d'entrées  $x_1, x_2$ et $x_3$  qui sont dans $[0; 1]$ il est donc composé de trois paramètres $w_1, w_2$ et  $w_3$ ainsi que du biais $b$. On note généralement $z$ la sortie de la fonction affine.

$$z = w_1x_1 + w_2x_2 + w_3x_3 + b$$

Le point clef d'un neurone c'est que les valeurs d'entrées sont dans $[0; 1]$ pour représenter leur contribution et par conséquent la sortie du neurone doit également être dans $[0; 1]$. Pour cela on applique une fonction bijective de $\mathbb{R}$ dans $[0; 1]$ comme la sigmoïde ou la fonction ReLU.

Dans la suite nous utiliserons la fonction sigmoïde. Donc la fonction générale d'un neurone est :

$$f(x) = a =\sigma(w_1x_1 + w_2x_2 + w_3x_3 + b)$$

On appelle ce nombre l'activité du neurone.

En forme vectorielle cela donne : 

$$f(x) = \sigma(wx + b)$$

### Sigmoïde

$$\sigma(x) = \frac{1}{1 + \exp(-x)}$$

### ReLU

$$f(x)  = max(0, x)$$


## Un réseau 

Un réseau est donc un ensemble de données d'entrées et de neurones, qui sont répartis en différentes couches. 

La couche zéro est la donnée d'entrée  représentés par différents paramètres. Dans notre cas d'étude une image du data set est représentée par les valeurs RGB normalisées de ses 28x28 = 784 pixels.

Ensuite on retrouve plusieurs couches composées de plusieurs neurones. Dans le cas d'étude j'ai choisi de mettre en place deux couches de 16 neurones. Ainsi les variables d'entrée d'un neurone d'une certaine couche sont les sorties des neurones de la couche précédente.

Le réseau se termine par une couche de prédiction, ici donc 10 neurones (chiffres de 0 à 9). Cette couche sert à déterminer le résultat du modèle. On peut normaliser l'ensemble des résultats des neurones pour exploiter les résultats en pourcentage.

![Donnée type du data set](assets/architecture_reseau_mnist.png)

Par conséquent avec ce réseau de neurones on a :$16\times(784+1) + 16\times(16 +1) + 10*(16 +1) = 13002$ paramètres ! 

### Formules générales

En notant $l$ le numéro de couche à laquelle le neurone appartient et $i$ le i-ème neurone on a :

$$z_i^{(l)} = \sum\limits_{k=1}^N w_{i,k}^{(l)}a_k^{(l-1)} + b_i^{(l)}$$
$$a_i^{(l)} = \sigma(z_i^{(l)})$$

En version matricielle on a 

$$z^{(l)} =  W^{(l)}a^{(l-1)} + b^{(l)}$$
$$a^{(l)} =  \sigma(z^{(l)})$$

## Evaluation de la performance 

Une fois l'activité de la dernière couche calculée il faut interprétée le résultat et même évaluer sa performance. Dans le cas de notre projet pour chaque data étiquetée on génère un vecteur colonne $y$ de 10 éléments, où tous les éléments sont nulles sauf celui de l'étiquette qui vaut $1$.
Il s'agit d'un encodage **one hot**, par exemple pour un 8 on a : 
$$y =\left( \begin{array}{c}
0 \\
0 \\
0 \\
0 \\
0 \\
0 \\
0 \\
0 \\
1 \\
0 \\
\end{array} \right)$$

Pour évaluer la performance du modèle on va donc tout simplement calculée la fonction cout (ou loss  en anglais) qui est tout simplement l'erreur quadratique moyenne.
En notant $L$ la dernière couche du réseau on a une fonction de cout pour une valeur.

$$g(x) = \sum\limits_{i = 0}^9 (a_i^{(L)} - y_i)^2$$

Une fonction de cout étant propre à un jeux de données les variables d'entrées de la fonction sont les poids et biais, en notant $E$ l'ensemble des données d'entrainement on a :

$$C(w, b) = \frac{1}{|E|}\sum\limits_{x\in E} ||a^{(L)}(x) - y(x)||^2$$

**NB** : *La fonction MSE (erreur quadratique moyenne) n'est pas la seule fonction possible.*

## Back propagation

La fonction cout est donc une fonction assez complexe composée d'un grand nombre de paramètres (13 002 dans le cas d'étude).

L'objectif est donc pour avoir un modèle le plus précis d'avoir une valeur de cout le plus petit possible. Pour cela on va donc chercher à optimiser les paramètres pour trouver un minimum.
L'analogie avec une fonction d'une seule variable d'entrée c'est de se rapprocher petit à petit de la bonne variable en suivant la tangente de la courbe.
A plusieurs paramètres on va donc utiliser la notion de gradient. 

### Erreur locale

Pour savoir comment doivent évolués les paramètres de chaque neurones, on introduit la notion d'erreur locale dû à $\delta_j^{(l)}$ pour le $j$-ème neurone de la $l$-ème couche, dépendante d'un data $x$. 

$$\delta_j^{(l)}=\frac{\partial C_x}{\partial z_j^{(l)}}$$

Par la règle de la chaîne on a 

$$\delta_j^{(l)}=\frac{\partial C_x}{\partial a_j^{(l)}}\frac{\partial a_j^{(l)}}{\partial z_j^{(l)}}$$
D'où
$$\delta_j^{(L)}=2(a_j^{(L)}(x)-y_j(x))\sigma'(z_j^{(L)})$$
et 
$$\delta_j^{(l)} = \frac{\partial C_x}{\partial z_j^{(l)}} = \sum_k \frac{\partial C_x}{\partial z_k^{(l+1)}}\frac{\partial z_k^{(l+1)}}{\partial a_j^{(l)}}\frac{\partial a_j^{(l)}}{\partial z_j^{(l)}} = \left(\sum_k \delta_k^{(l+1)}\, w_{kj}^{(l+1)}\right)\sigma'\!\left(z_j^{(l)}\right)$$

**NB** : *La deuxième égalité est simplement le théorème de dérivation composée à plusieurs variables*


De manière matricielle cela donne
$$
\begin{cases}
	\delta^{(L)} = 2(a^{(L)} - y)\odot\sigma'(z^{(L)}) \\
\delta^{(l)} = \left(W^{(l+1)T}\delta^{(l+1)}\right)\odot\sigma'(z^{(l)})
\end{cases}
$$

**NB** : $\odot$ *représente le produit de Hadamard, c'est-à-dire le produit terme à terme*

### Dérivées partielles


Par la règle de la chaine on a
$$\frac{\partial C_x}{\partial W^{(l)}} = \frac{\partial C_x}{\partial z^{(l)} }\frac{\partial z^{(l)} }{\partial W^{(l)}}$$
$$= \delta^{(l)}a^{(l-1)T}$$


On pour le biais

$$\frac{\partial C_x}{\partial b^{(l)}} = \frac{\partial C_x}{\partial z^{(l)} }\frac{\partial z^{(l)} }{\partial b^{(l)}}$$
$$= \delta^{(l)}$$

Ceci était vrai pour une seule donnée, pour optimiser les paramètres pour l'ensemble des données on moyenne le gradients sur un ensemble de données.

Dans la théorie il faudrait donc qu'on effectue l'évolution des paramètres de la façon suivante : 
$$W^{(l)}\leftarrow W^{(l)} -\frac{1}{|E|}\sum\limits_{x\in E}\frac{\partial C_x}{\partial W^{(l)}}$$
$$b^{(l)}\leftarrow b^{(l)} -\frac{1}{|E|}\sum\limits_{x\in E}\frac{\partial C_x}{\partial b^{(l)}}$$

Dans la réalité la norme des gradients est souvent trop grande pour trouver le minimum de la fonction, on a donc une divergence des paramètres. Pour régler ce problème on introduit $\eta$ le taux d'apprentissage (learning rate) souvent très petit devant 1. 
On obtient alors 
$$W^{(l)}\leftarrow W^{(l)} -\frac{\eta}{|E|}\sum\limits_{x\in E}\frac{\partial C_x}{\partial W^{(l)}}$$
$$b^{(l)}\leftarrow b^{(l)} -\frac{\eta}{|E|}\sum\limits_{x\in E}\frac{\partial C_x}{\partial b^{(l)}}$$

Il ne reste plus qu'à effectuer la back propagation un nombre suffisant de fois pour avoir un résultat acceptable.








