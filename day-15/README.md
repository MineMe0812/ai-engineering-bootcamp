# Day 15 --- Training, Inference and Model Deployment

## Learning objectives

Turn a trained model into a reusable prediction function and expose it
through a REST API.

## Lessons covered

1.  Training versus inference.
2.  Loading saved model weights.
3.  Building a prediction function.
4.  Preparing new input data consistently.
5.  Creating a REST API with FastAPI.
6.  Mini-project: Crypto Trend Prediction API.

## Practical project

Loaded the selected Model A checkpoint and the fitted `StandardScaler`.
Built a prediction pipeline that: 1. Accepts market feature values. 2.
Creates a DataFrame in the expected feature order. 3. Applies the saved
scaler. 4. Converts the scaled values into a PyTorch tensor. 5. Runs
inference with `model.eval()` and `torch.no_grad()`. 6. Converts logits
to a predicted class and returns the class name.

Created a FastAPI application with a home route and `POST /predict`.
Tested the API through Swagger at `/docs`.

## Model features

-   `price_change`
-   `volume_change`
-   `volatility`
-   `price_volume_interaction`
-   `absolute_price_change`

## Important concepts

-   Training updates model weights; inference uses existing weights to
    make predictions.
-   A checkpoint contains weights, so the matching model architecture
    must be recreated.
-   Use the same fitted scaler used during training; do not fit a new
    scaler on each prediction.
-   Preserve feature names and order.
-   FastAPI exposes Python functions through HTTP endpoints.
-   The API should receive raw feature values if the prediction pipeline
    applies the scaler internally.

## What I can do now

I can load a saved PyTorch model, prepare a single inference input
consistently and expose predictions through a FastAPI endpoint.
