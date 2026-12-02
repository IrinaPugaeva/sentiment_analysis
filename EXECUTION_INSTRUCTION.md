# Execution Instructions

The Sentimental Analysis process can be executed in 2 to 3 steps.

- Install Python Dependencies
- Run Jupter Notebook File, Train & Generate Sentimental Model (OPTIONAL)
- Run Sentimental Model w/ Web UI

Please ensure that you are using `Python 3.14 or Newer`

## Install Python Dependencies
To install the required Python dependencies, you can use pip.
Open terminal in the folder, and run the below script

```bash
pip install -r requirements.txt
```

Once the dependencies are installed, you can proceed to the next step.

## Run Jupyter Notebook File (OPTIONAL)

---> Note that it is optional to run the notebook file & train the model again. The code base already provide a pre-trained version
of the final model. If you need to check the code, and its content, you may upload it to `Google Collab`. You may skip to next step

To train the model locally, you can use the Jupyter Notebook file.
Open terminal in the folder, and run the below script

```bash
jupyter notebook sentiment_analysis.ipynb
```

Once the notebook is opened, you can run the cells one by one.

## Run Sentimental Model w/ Web UI
To run the final Web UI that use the trained model, you can use the below script.

> **Note:** The first run requires an internet connection so `main.py` can fetch the base `google/electra-small-discriminator` configuration from Hugging Face before loading the fine-tuned weights from `model/sentiment_classifier.pt`. After the first run, it is cached locally.

```bash
python main.py
```

After successful run, the script should open a browser and take you to the UI.
