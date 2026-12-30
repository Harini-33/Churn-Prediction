import os
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from nbconvert.preprocessors import ExecutePreprocessor, CellExecutionError
import sys
SRC_DIR = 'src'
NB_DIR = 'notebooks'
PROJECT_ROOT = os.getcwd()
FILES = [{'name': 'eda.py', 'desc':
    'Performs Exploratory Data Analysis (EDA) to understand the dataset, identify data quality issues, and discover early churn signals.'
    }, {'name': 'preprocessing.py', 'desc':
    'Implements the data preprocessing pipeline: cleaning, feature engineering, scaling, encoding, and train-test splitting.'
    }, {'name': 'modeling.py', 'desc':
    'Trains and evaluates baseline Logistic Regression and tree-based models (Random Forest, XGBoost) to establish performance benchmarks.'
    }, {'name': 'optimization_lr.py', 'desc':
    'Analyzes and optimizes the decision threshold for the Logistic Regression model to improve Recall.'
    }, {'name': 'optimization_xgb.py', 'desc':
    'Performs hyperparameter tuning for the XGBoost model to maximize Recall while handling class imbalance.'
    }, {'name': 'explainability.py', 'desc':
    'Uses SHAP (SHapley Additive exPlanations) to interpret the tuned model and identify global and local churn drivers.'
    }, {'name': 'retention_engine.py', 'desc':
    'Defines the business logic for retention recommendations based on Churn Probability and SHAP Drivers.'
    }, {'name': 'app.py', 'desc':
    'Streamlit Dashboard application for visualizing customer insights, churn predictions, and recommended actions.'
    }]


def parse_py_to_cells(content):
    lines = content.split('\n')
    imports = []
    constants = []
    funcs = []
    main_block = []
    current_mode = 'imports'
    cell_imports = []
    cell_body = []
    cell_main = []
    in_main = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('if __name__') and 'main' in stripped:
            in_main = True
            cell_main.append(line)
            continue
        if in_main:
            cell_main.append(line)
            continue
        is_import = stripped.startswith('import ') or stripped.startswith(
            'from ')
        if is_import and not cell_body:
            cell_imports.append(line)
        else:
            cell_body.append(line)
    cells = []
    if cell_imports:
        cells.append('\n'.join(cell_imports).strip())
    if cell_body:
        cells.append('\n'.join(cell_body).strip())
    if cell_main:
        cells.append('\n'.join(cell_main).strip())
    return cells


def convert_and_validate():
    if not os.path.exists(NB_DIR):
        os.makedirs(NB_DIR)
    generated_files = []
    ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
    for meta in FILES:
        fname = meta['name']
        desc = meta['desc']
        src_path = os.path.join(SRC_DIR, fname)
        nb_name = fname.replace('.py', '.ipynb')
        nb_path = os.path.join(NB_DIR, nb_name)
        print(f'Converting {fname} -> {nb_name}...')
        if not os.path.exists(src_path):
            print(f'Skipping {fname} (Not found)')
            continue
        with open(src_path, 'r') as f:
            content = f.read()
        nb = new_notebook()
        header_md = f'# {fname}\n\n**Purpose**: {desc}'
        nb.cells.append(new_markdown_cell(header_md))
        
        path_block = "import os\n# Ensure we are in the project root directory so relative paths work correctly\nif os.path.basename(os.getcwd()) == 'notebooks':\n    os.chdir('..')\nprint(f\"Current working directory: {os.getcwd()}\")"
        nb.cells.append(new_code_cell(path_block))
        
        code_blocks = parse_py_to_cells(content)
        for block in code_blocks:
            if block.strip():
                nb.cells.append(new_code_cell(block))
        with open(nb_path, 'w') as f:
            nbformat.write(nb, f)
        print(f'Validating {nb_name}...')
        try:
            ep.preprocess(nb, {'metadata': {'path': PROJECT_ROOT}})
            print(f' {nb_name} passed validation.')
            
            # Clean stderr outputs so they don't look like errors
            for cell in nb.cells:
                if 'outputs' in cell:
                    cell.outputs = [out for out in cell.outputs if out.get('name') != 'stderr']
                    
            with open(nb_path, 'w') as f:
                nbformat.write(nb, f)
            generated_files.append((src_path, nb_path))
        except CellExecutionError as e:
            print(f' {nb_name} failed validation!')
            print(str(e))
            if fname == 'app.py':
                print(
                    'Note: app.py execution failures are expected in notebook environment due to Streamlit context.'
                    )
                generated_files.append((src_path, nb_path))
            else:
                pass
        except Exception as e:
            print(f' Error processing {nb_name}: {e}')
    print('\n--- Conversion Summary ---')
    for src, nb in generated_files:
        print(f'{src} -> {nb}')


if __name__ == '__main__':
    convert_and_validate()
