[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-2e0aaae1b6195c2367325f4f02e2d04e9abb55f0b24a779b69b11b9e10269abc.svg)](https://classroom.github.com/online_ide?assignment_repo_id=21953762&assignment_repo_type=AssignmentRepo)
# RUC Practical AI - Final Project: (Emotion Detection from Speech Using Deep Learning)


### **Purpose**:
The purpose of this project is to develop an Speech Emotion Recognition (SER) system that can accurately identify human emotions from speech signals using deep learning techniques. By extracting meaningful acoustic features such as ZCR, RMS, and MFCCs and training a convolutional neural network, the system aims to improve emotion-aware human–computer interaction. This project also emphasizes model interpretability and scalability, making it suitable for real-world applications such as virtual assistants, call-center analytics, and mental health monitoring.

### **Authors**
- **Bharath Kumar Toutireddy** (bt418@scarletmail.rutgers.edu)
- **Venkata Pramid Reddy Mitta** (vm751@scarletmail.rutgers.edu)

*Both authors contributed equally to the development, training, and documentation of this project.*

### **Usage Instructions**:

Steps to Run the project Code:

1. Clone the repository
```sh
git clone https://github.com/ruc-practical-ai-fall-2025/final-project-Bharath26214.git
```
2. Make sure you have docker installed on your machine and open the project folder in a docker container. The project should set itself up automatically. 
OR if you choose not to use docker, pyproject.toml file contains all the required libraries which can be easily installed all together using poetry or manually using pip in command line. 
```sh
pip install libraryName
```

3. Go through finalproject.ipynb for a detailed walkthrough of the entire project.
4. Go to the results section to view the complete results of our research and the modules directory consists of different importable python modules and classes. 

### **Feature Roadmap**:

**Phase 1:**
- Audio Preprocessing.
- Splitting the data into train and test data.

**Phase 2:**
- Data Augmentation Adding Noise and Pitch. 
- Extracting Acoustic Features such as MFCC, ZCR and RMS.
- Visualizing the features.

**Phase 3:**
- Model Training and Evaluation using tuned CNN.
- Model Explainability using Captum (Integrated Gradients).
- Feature-level Attribution Visualization.

**Phase 4:**
- Model Deployment via ONNX.

### **Contributing**

Contributions are welcome and encouraged. If you are interested in improving the Speech Emotion Recognition (SER) system, you can:
* **Improve Model Architectures:** Experiment with deeper Transformer layers or hybrid CNN-RNN structures to improve accuracy.
* **Dataset Expansion:** Integrate additional datasets (e.g., MELD or CREMA-D) to improve cross-linguistic generalization.
* **Enhance Explainability:** Develop new visualizations for feature-level attribution using Captum or SHAP.
* **Pipeline Optimization:** Refine the training and evaluation scripts for faster inference or lower memory footprints.

#### **Contribution Guidelines**

1. **Fork the repository** and create a feature branch (`git checkout -b feature/AmazingFeature`).
2. **Maintain Software Hygiene:** Ensure all new complex logic is moved into the `modules/` directory rather than added to the notebook cells.
3. **Code Styling:** Run the **Black Formatter** on all Python files before committing.
4. **Submit a Pull Request:** Provide a clear, detailed description of your changes and their impact on model performance.

### **License:**

MIT License

Copyright (c) 2025 Bharath Kumar Toutireddy, Venkata Pramid Reddy Mitta

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction...

### **Contact:**:

- Name: Venkata Pramid Reddy Mitta
- Email: vm751@scarletmail.rutgers.edu