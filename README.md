# Introduction aux arbres de décision boostés (XGBoost)

> **Source et attribution** : traduction française non officielle du tutoriel [Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html), issu de la documentation officielle du projet XGBoost et de ses contributeurs.
>
> [Texte source original (model.rst)](https://github.com/dmlc/xgboost/blob/master/doc/tutorials/model.rst) · [Licence Apache 2.0 du projet](https://github.com/dmlc/xgboost/blob/master/LICENSE).
>
> Modifications : traduction française assistée par IA, mise en forme Markdown pour GitHub et précisions mathématiques signalées en fin de document. Les illustrations proviennent du [dépôt dmlc/web-data](https://github.com/dmlc/web-data). Une copie de la licence Apache 2.0 est fournie dans [LICENSE-XGBoost.txt](LICENSE-XGBoost.txt).

## Sommaire

- [Introduction](#introduction)
- [1. Éléments de l'apprentissage supervisé](#1-éléments-de-lapprentissage-supervisé)
  - [1.1. Modèle et paramètres](#11-modèle-et-paramètres)
  - [1.2. Fonction objectif : perte d'entraînement + régularisation](#12-fonction-objectif--perte-dentraînement--régularisation)
  - [1.3. Pourquoi introduire ce principe général ?](#13-pourquoi-introduire-ce-principe-général-)
- [2. Ensembles d'arbres de décision](#2-ensembles-darbres-de-décision)
- [3. Boosting d'arbres (Tree Boosting)](#3-boosting-darbres-tree-boosting)
  - [3.1. Entraînement additif (Additive Training)](#31-entraînement-additif-additive-training)
  - [3.2. Complexité du modèle (Model Complexity)](#32-complexité-du-modèle-model-complexity)
  - [3.3. Score de la structure de l'arbre (Structure Score)](#33-score-de-la-structure-de-larbre-structure-score)
  - [3.4. Apprentissage de la structure de l'arbre](#34-apprentissage-de-la-structure-de-larbre)
    - [Limites de l'apprentissage additif des arbres](#limites-de-lapprentissage-additif-des-arbres)
- [4. Conclusion sur XGBoost](#4-conclusion-sur-xgboost)
- [Notes sur la traduction](#notes-sur-la-traduction)
- [Références et licence](#références-et-licence)

## Introduction

XGBoost signifie « Extreme Gradient Boosting » (boosting de gradient extrême). Le terme « Gradient Boosting » provient de l'article de Friedman intitulé *Greedy Function Approximation: A Gradient Boosting Machine*.

Le concept d'**arbres de décision boostés par gradient** (*Gradient Boosted Trees*) existe depuis un certain temps et de nombreuses ressources sont disponibles sur ce sujet. Ce tutoriel présente les arbres boostés de manière autonome et rigoureuse, en s'appuyant sur les principes de l'apprentissage supervisé. Cette explication se veut plus claire, plus formelle et permet de comprendre les raisons derrière la formulation du modèle utilisé dans XGBoost.

## 1. Éléments de l'apprentissage supervisé

XGBoost est utilisé pour résoudre des problèmes d'apprentissage supervisé, dans lesquels nous utilisons des données d'entraînement $`x_i`$, comportant plusieurs variables explicatives (*features*), pour prédire une variable cible $`y_i`$. Avant d'étudier spécifiquement les arbres, rappelons les éléments fondamentaux de l'apprentissage supervisé.

### 1.1. Modèle et paramètres

Le **modèle**, en apprentissage supervisé, désigne généralement la structure mathématique permettant de prédire une valeur $`y_i`$ à partir des données d'entrée $`x_i`$.

Un exemple courant est le modèle linéaire, dans lequel la prédiction est donnée par :

```math
\hat{y}_i = \sum_j \theta_j x_{ij}
```

Il s'agit d'une combinaison linéaire pondérée des variables d'entrée. La valeur prédite peut avoir différentes interprétations selon la tâche réalisée, notamment la régression ou la classification. Par exemple, une transformation logistique peut être appliquée pour obtenir la probabilité d'appartenance à la classe positive dans une régression logistique. Cette valeur peut également servir de score lorsque nous souhaitons classer les résultats.

Les **paramètres** constituent la partie inconnue du modèle que nous devons apprendre à partir des données. Dans les problèmes de régression linéaire, ce sont les coefficients $`\theta`$. Nous utiliserons généralement $`\theta`$ pour désigner l'ensemble des paramètres du modèle, même si cette notation est simplifiée.

### 1.2. Fonction objectif : perte d'entraînement + régularisation

En choisissant judicieusement les valeurs de $`y_i`$, nous pouvons représenter différentes tâches, telles que la régression, la classification et le classement (*ranking*).

L'**entraînement** du modèle consiste à déterminer les meilleurs paramètres $`\theta`$, permettant d'ajuster au mieux le modèle aux données d'entraînement $`x_i`$ et aux valeurs cibles $`y_i`$. Pour entraîner le modèle, nous devons définir une **fonction objectif**, qui mesure la qualité de son ajustement aux données d'entraînement.

Une caractéristique essentielle des fonctions objectifs est qu'elles se composent de deux parties : la perte d'entraînement (*training loss*) et le terme de régularisation (*regularization term*).

```math
\text{obj}(\theta) = L(\theta) + \Omega(\theta)
```

Ici, $`L`$ est la fonction de perte d'entraînement et $`\Omega`$ le terme de régularisation. La fonction de perte mesure la capacité prédictive du modèle sur les données d'entraînement. Un choix courant pour $`L`$ est la perte quadratique, donnée ici par :

```math
L(\theta) = \sum_i (y_i-\hat{y}_i)^2
```

Une autre fonction de perte couramment utilisée est la perte logistique (*logistic loss*), employée dans la régression logistique :

```math
L(\theta) = \sum_i \left[y_i\ln(1+e^{-\hat{y}_i}) + (1-y_i)\ln(1+e^{\hat{y}_i})\right]
```

Le **terme de régularisation** est celui que l'on oublie généralement d'ajouter. Il contrôle la complexité du modèle, ce qui aide à éviter le surapprentissage (*overfitting*).

Cela peut sembler abstrait. Considérons le problème illustré dans la figure suivante. Nous cherchons à ajuster visuellement une fonction en escalier aux points de données situés dans le coin supérieur gauche de l'image. Parmi les trois solutions, laquelle représente le meilleur ajustement ?

![Fonctions en escalier et compromis biais-variance](https://raw.githubusercontent.com/dmlc/web-data/master/xgboost/model/step_fit.png)

La bonne réponse est indiquée en rouge. Demandez-vous si cet ajustement vous semble raisonnable. Le principe général est que nous souhaitons obtenir un modèle à la fois **simple et performant sur le plan prédictif**. Le compromis entre ces objectifs est également appelé **compromis biais-variance** (*bias-variance tradeoff*) en apprentissage automatique.

### 1.3. Pourquoi introduire ce principe général ?

Les éléments présentés précédemment constituent les fondements de l'apprentissage supervisé et les composants naturels des bibliothèques d'apprentissage automatique. Par exemple, vous devriez être capable de décrire les différences et les similitudes entre les arbres boostés par gradient et les forêts aléatoires (*Random Forests*).

Comprendre le processus de manière formelle permet également de mieux comprendre l'objectif que nous cherchons à optimiser, ainsi que les raisons justifiant l'utilisation de méthodes heuristiques telles que l'élagage (*pruning*) et le lissage (*smoothing*).

## 2. Ensembles d'arbres de décision

Maintenant que nous avons présenté les éléments de l'apprentissage supervisé, intéressons-nous aux arbres de décision. Commençons par le type de modèle choisi par XGBoost : les **ensembles d'arbres de décision** (*Decision Tree Ensembles*).

Un modèle d'ensemble d'arbres est constitué d'arbres de classification et de régression, appelés CART (*Classification and Regression Trees*). Voici un exemple simple de CART permettant de déterminer si une personne appréciera un jeu vidéo fictif X.

![Exemple d'arbre CART](https://raw.githubusercontent.com/dmlc/web-data/master/xgboost/model/cart.png)

Nous répartissons les membres d'une famille dans différentes feuilles de l'arbre et leur attribuons le score associé à leur feuille respective. Dans la formulation utilisée ici, un CART diffère légèrement d'un arbre de décision dont les feuilles contiennent uniquement des valeurs de décision. Un score réel est associé à chacune des feuilles, ce qui permet des interprétations allant au-delà de la simple classification. Cela permet également une approche rigoureuse et unifiée de l'optimisation, comme nous le verrons plus loin.

En général, un seul arbre n'est pas suffisamment performant pour être utilisé en pratique. Nous utilisons donc un modèle d'ensemble qui additionne les prédictions de plusieurs arbres.

![Ensemble constitué de deux arbres CART](https://raw.githubusercontent.com/dmlc/web-data/master/xgboost/model/twocart.png)

Voici un exemple d'ensemble composé de deux arbres. Les scores prédits par chaque arbre sont additionnés afin d'obtenir le score final. En observant cet exemple, nous remarquons un élément important : les deux arbres cherchent à **se compléter mutuellement**.

Mathématiquement, nous pouvons écrire notre modèle sous la forme :

```math
\hat{y}_i = \sum_{k=1}^K f_k(x_i), \qquad f_k \in \mathcal{F}
```

Ici, $`K`$ est le nombre d'arbres, $`f_k`$ est une fonction appartenant à l'espace fonctionnel $`\mathcal{F}`$, et $`\mathcal{F}`$ représente l'ensemble de tous les arbres CART possibles. La fonction objectif à optimiser est donnée par :

```math
\text{obj}(\theta) = \sum_{i=1}^n l(y_i,\hat{y}_i) + \sum_{k=1}^K \omega(f_k)
```

où $`\omega(f_k)`$ représente la complexité de l'arbre $`f_k`$, que nous définirons plus précisément par la suite.

Voici maintenant une question piège : quel est le modèle utilisé dans les forêts aléatoires ? Des ensembles d'arbres ! Les forêts aléatoires et les arbres boostés appartiennent donc à la même famille de modèles ; la différence provient de la manière dont nous les entraînons.

Cela signifie que, si vous développez un service de prédiction pour des ensembles d'arbres, vous n'avez besoin de le développer qu'une seule fois pour qu'il fonctionne à la fois avec les forêts aléatoires et les arbres boostés par gradient (en tenant compte de leur mode d'agrégation). Consultez [Treelite](https://treelite.readthedocs.io/en/latest/index.html) pour un exemple concret. C'est un exemple de l'intérêt de bien comprendre les principes fondamentaux de l'apprentissage supervisé.

## 3. Boosting d'arbres (Tree Boosting)

Maintenant que nous avons présenté le modèle, intéressons-nous à son entraînement : comment devons-nous apprendre les arbres ? La réponse est la même que pour tous les modèles d'apprentissage supervisé : **définir une fonction objectif et l'optimiser !**

Considérons la fonction objectif suivante, qui doit toujours contenir une fonction de perte d'entraînement et un terme de régularisation :

```math
\text{obj} = \sum_{i=1}^n l(y_i,\hat{y}_i^{(t)}) + \sum_{k=1}^t \omega(f_k)
```

Ici, $`t`$ représente le nombre d'arbres dans notre ensemble. Chaque étape d'entraînement ajoute un nouvel arbre, de sorte qu'à l'étape $`t`$, l'ensemble contient $`K=t`$ arbres.

### 3.1. Entraînement additif (Additive Training)

La première question est la suivante : quels sont les **paramètres** des arbres ? Ce que nous devons apprendre correspond aux fonctions $`f_k`$, chacune contenant la structure de l'arbre et les scores associés aux feuilles. Apprendre la structure d'un arbre est beaucoup plus difficile que résoudre un problème d'optimisation traditionnel, dans lequel il suffit de calculer le gradient.

Il est irréalisable, en pratique, d'apprendre tous les arbres simultanément. Nous utilisons donc une stratégie additive : nous conservons ce que nous avons déjà appris et ajoutons un nouvel arbre à chaque étape. Nous notons la valeur prédite à l'étape $`t`$ par $`\hat{y}_i^{(t)}`$. Nous obtenons alors :

```math
\begin{aligned}
\hat{y}_i^{(0)} &= 0\\
\hat{y}_i^{(1)} &= f_1(x_i) = \hat{y}_i^{(0)} + f_1(x_i)\\
\hat{y}_i^{(2)} &= f_1(x_i)+f_2(x_i) = \hat{y}_i^{(1)}+f_2(x_i)\\
&\dots\\
\hat{y}_i^{(t)} &= \sum_{k=1}^t f_k(x_i) = \hat{y}_i^{(t-1)}+f_t(x_i)
\end{aligned}
```

Il reste à répondre à la question suivante : quel arbre souhaitons-nous ajouter à chaque étape ? Une approche naturelle consiste à ajouter l'arbre qui optimise notre fonction objectif.

```math
\begin{aligned}
\text{obj}^{(t)} &= \sum_{i=1}^n l(y_i,\hat{y}_i^{(t)})+\sum_{k=1}^t\omega(f_k)\\
&= \sum_{i=1}^n l(y_i,\hat{y}_i^{(t-1)}+f_t(x_i))+\omega(f_t)+\text{constante}
\end{aligned}
```

Si nous utilisons la perte quadratique, la fonction objectif devient :

```math
\begin{aligned}
\text{obj}^{(t)} &= \sum_{i=1}^n (y_i-(\hat{y}_i^{(t-1)}+f_t(x_i)))^2+\sum_{k=1}^t\omega(f_k)\\
&= \sum_{i=1}^n [2(\hat{y}_i^{(t-1)}-y_i)f_t(x_i)+f_t(x_i)^2]+\omega(f_t)+\text{constante}
\end{aligned}
```

La forme de la perte quadratique est particulièrement pratique, car elle contient un terme du premier ordre, lié au résidu, et un terme quadratique. Pour d'autres fonctions de perte, par exemple la perte logistique, il n'est pas aussi facile d'obtenir une expression simple. Dans le cas général, nous utilisons donc un **développement de Taylor de la fonction de perte à l'ordre deux** :

```math
\text{obj}^{(t)} \approx \sum_{i=1}^n \left[l(y_i,\hat{y}_i^{(t-1)})+g_i f_t(x_i)+\frac12 h_i f_t^2(x_i)\right]+\omega(f_t)+\text{constante}
```

Les valeurs $`g_i`$ et $`h_i`$ sont définies comme suit :

```math
\begin{aligned}
g_i &= \partial_{\hat{y}_i^{(t-1)}} l(y_i,\hat{y}_i^{(t-1)})\\
h_i &= \partial_{\hat{y}_i^{(t-1)}}^2 l(y_i,\hat{y}_i^{(t-1)})
\end{aligned}
```

Autrement dit, $`g_i`$ représente la dérivée première de la fonction de perte et $`h_i`$ sa dérivée seconde. Après avoir supprimé tous les termes constants, la fonction objectif approchée spécifique à l'étape $`t`$ devient :

```math
\sum_{i=1}^n \left[g_i f_t(x_i)+\frac12 h_i f_t^2(x_i)\right]+\omega(f_t)
```

Cette expression devient notre objectif d'optimisation pour le nouvel arbre. Un avantage important de cette définition est que, pour une régularisation donnée, la fonction objectif ne dépend de la perte initiale qu'à travers les valeurs de $`g_i`$ et $`h_i`$. C'est ainsi que XGBoost prend en charge les **fonctions de perte personnalisées**. Nous pouvons optimiser différentes fonctions de perte, notamment celles utilisées dans la régression logistique et le classement par paires (*pairwise ranking*), en utilisant le même algorithme d'optimisation, qui prend $`g_i`$ et $`h_i`$ en entrée.

### 3.2. Complexité du modèle (Model Complexity)

Nous avons présenté l'étape d'entraînement, mais il reste un élément important : le **terme de régularisation** ! Nous devons définir la complexité de l'arbre $`\omega(f)`$. Pour cela, précisons d'abord la définition de l'arbre $`f(x)`$ :

```math
f_t(x)=w_{q(x)}, \qquad w\in\mathbb{R}^T, \qquad q:\mathbb{R}^d\rightarrow\{1,2,\ldots,T\}
```

Ici, $`w`$ est le vecteur des scores associés aux feuilles, $`q`$ est une fonction qui affecte chaque observation à sa feuille, $`T`$ est le nombre de feuilles et $`d`$ le nombre de variables explicatives.

Dans XGBoost, nous définissons la complexité de l'arbre comme suit :

```math
\omega(f)=\gamma T+\frac12\lambda\sum_{j=1}^T w_j^2
```

Il existe plusieurs manières de définir la complexité d'un arbre, mais cette formulation fonctionne bien en pratique. La régularisation est un aspect que de nombreuses bibliothèques d'arbres de décision traditionnelles traitent avec moins d'attention. Les méthodes traditionnelles d'apprentissage des arbres se concentraient principalement sur la réduction de l'impureté, tandis que le contrôle de la complexité était laissé à des méthodes heuristiques. En définissant formellement cette complexité, nous pouvons mieux comprendre ce que nous apprenons et obtenir des modèles performants dans des conditions réelles.

### 3.3. Score de la structure de l'arbre (Structure Score)

Voici la partie magique de la démonstration mathématique. Après avoir reformulé le modèle de l'arbre, nous pouvons écrire la fonction objectif associée au $`t`$-ième arbre comme suit :

```math
\begin{aligned}
\text{obj}^{(t)} &\approx \sum_{i=1}^n [g_iw_{q(x_i)}+\frac12 h_iw_{q(x_i)}^2]+\gamma T+\frac12\lambda\sum_{j=1}^T w_j^2\\
&=\sum_{j=1}^T \left[\left(\sum_{i\in I_j}g_i\right)w_j+\frac12\left(\sum_{i\in I_j}h_i+\lambda\right)w_j^2\right]+\gamma T
\end{aligned}
```

Ici, $`I_j=\{i\mid q(x_i)=j\}`$ représente l'ensemble des indices des observations affectées à la $`j`$-ième feuille. Nous avons modifié l'indice de sommation, car toutes les observations appartenant à une même feuille reçoivent le même score.

Nous pouvons simplifier davantage cette expression en définissant :

```math
G_j=\sum_{i\in I_j}g_i, \qquad H_j=\sum_{i\in I_j}h_i
```

Nous obtenons alors la fonction objectif simplifiée :

```math
\text{obj}^{(t)}=\sum_{j=1}^T\left[G_jw_j+\frac12(H_j+\lambda)w_j^2\right]+\gamma T
```

Dans cette équation, les poids $`w_j`$ sont indépendants les uns des autres. L'expression $`G_jw_j+\frac12(H_j+\lambda)w_j^2`$ est quadratique. Pour une structure d'arbre donnée $`q(x)`$, les poids optimaux et la meilleure valeur de la fonction objectif sont donc, lorsque les dénominateurs sont strictement positifs :

```math
\begin{aligned}
w_j^* &= -\frac{G_j}{H_j+\lambda}\\
\text{obj}^* &= -\frac12\sum_{j=1}^T\frac{G_j^2}{H_j+\lambda}+\gamma T
\end{aligned}
```

Cette dernière équation permet de mesurer la **qualité d'une structure d'arbre** $`q(x)`$.

![Illustration du calcul du score de la structure](https://raw.githubusercontent.com/dmlc/web-data/master/xgboost/model/struct_score.png)

Si tout cela semble compliqué, observons la figure afin de comprendre comment les scores sont calculés. Pour une structure d'arbre donnée, nous transférons les statistiques $`g_i`$ et $`h_i`$ vers les feuilles auxquelles appartiennent les observations. Nous additionnons ensuite ces statistiques au sein de chaque feuille et utilisons la formule précédente pour déterminer la qualité de l'arbre. Ce score est comparable à la mesure d'impureté utilisée dans un arbre de décision classique, à la différence qu'il prend également en compte la complexité du modèle.

### 3.4. Apprentissage de la structure de l'arbre

Maintenant que nous disposons d'une méthode pour mesurer la qualité d'un arbre, nous pourrions idéalement énumérer tous les arbres possibles et sélectionner le meilleur. En pratique, cela est irréalisable sur le plan computationnel. Nous essayons donc d'optimiser l'arbre un niveau à la fois.

Plus précisément, nous essayons de diviser une feuille en deux nouvelles feuilles. Le gain obtenu grâce à cette division est donné par :

```math
\text{Gain}=\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma
```

Cette formule peut être décomposée en quatre parties : la contribution de la nouvelle feuille gauche, celle de la nouvelle feuille droite, le retrait de la contribution de la feuille initiale et la pénalité de régularisation liée à la feuille supplémentaire.

Nous pouvons observer ici un fait important : si l'amélioration obtenue avant régularisation est inférieure à $`\gamma`$, il est préférable de ne pas ajouter cette branche. Cela correspond au principe des techniques d'**élagage** (*pruning*) utilisées dans les modèles à base d'arbres. En utilisant les principes de l'apprentissage supervisé, nous pouvons comprendre pourquoi ces techniques fonctionnent.

Pour les variables à valeurs réelles, nous souhaitons généralement rechercher une division optimale (*optimal split*). Pour effectuer cette recherche efficacement, nous classons toutes les observations dans l'ordre croissant, comme dans la figure suivante.

![Recherche de la meilleure division](https://raw.githubusercontent.com/dmlc/web-data/master/xgboost/model/split_find.png)

Un simple parcours de gauche à droite suffit pour calculer le score de structure de toutes les divisions possibles sur cette variable et identifier efficacement la meilleure division.

#### Limites de l'apprentissage additif des arbres

Puisqu'il est irréalisable d'énumérer toutes les structures d'arbres possibles, nous ajoutons une division à la fois. Cette approche fonctionne bien dans la plupart des situations, mais il existe des cas particuliers dans lesquels elle échoue. Dans ces situations, l'entraînement peut aboutir à un modèle dégénéré, car nous ne considérons qu'une seule dimension des variables explicatives à la fois.

Consultez l'article [Can Gradient Boosting Learn Simple Arithmetic?](http://mariofilho.com/can-gradient-boosting-learn-simple-arithmetic/) pour un exemple.

## 4. Conclusion sur XGBoost

Maintenant que vous comprenez ce que sont les arbres boostés, vous vous demandez peut-être : où est l'introduction à XGBoost ? XGBoost est précisément un outil dont la conception repose sur les principes formels présentés dans ce tutoriel !

Plus important encore, il a été développé en accordant une attention particulière à deux aspects fondamentaux : **l'optimisation des systèmes informatiques** (*Systems Optimization*) et **les principes de l'apprentissage automatique** (*Machine Learning Principles*).

L'objectif de cette bibliothèque est de repousser au maximum les limites des capacités de calcul des machines afin de fournir une bibliothèque **scalable** (capable de passer à l'échelle), **portable** et **précise**.

N'hésitez pas à l'essayer et, plus important encore, à partager vos connaissances avec la communauté en contribuant sous forme de code, d'exemples ou de tutoriels !

## Notes sur la traduction

- La formule de perte quadratique du texte original est une somme des erreurs quadratiques (SSE), et non une moyenne (MSE). La MSE est obtenue en divisant la somme par le nombre d'observations.
- Le développement de Taylor à l'ordre deux constitue une approximation ; les égalités suivantes portant sur l'objectif approché doivent être comprises dans ce cadre.
- Le gain de division contient déjà la pénalité $`-\gamma`$. Une division améliore l'objectif régularisé lorsque ce gain est strictement positif.
- Les fonctions de perte personnalisées doivent satisfaire les conditions mathématiques nécessaires à leur optimisation par XGBoost ; toutes les fonctions arbitraires ne sont pas adaptées.
- L'initialisation à zéro et la régularisation présentées correspondent à la formulation pédagogique du tutoriel ; l'implémentation peut inclure notamment un score initial et un taux d'apprentissage.

## Références et licence

- Documentation officielle XGBoost : [Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html).
- Dépôt source : [dmlc/xgboost — doc/tutorials/model.rst](https://github.com/dmlc/xgboost/blob/master/doc/tutorials/model.rst).
- Licence du projet original : [Apache License 2.0](https://github.com/dmlc/xgboost/blob/master/LICENSE). Une copie de cette licence accompagne cette traduction dans le fichier [LICENSE-XGBoost.txt](LICENSE-XGBoost.txt).

Traduction française non officielle ; les modifications par rapport au texte original sont indiquées ci-dessus. Les droits et mentions d'attribution du projet original restent applicables.
