# SYNAPSE
NSAI CV Screener

In order to execute the solution, follow below steps. Please note Python and Visual Studio Code must be installed on the system.

By now you must have cloned the solution from GitHub Repository in your local folder.

1. # Create a Virtual Python Environment.
-- On Visual Studio Code, open command pallette (Command + Shift + P) OR (Ctrl + Shift + P)
-- Python 3.10.19
-- Dependencies : requirements.txt

2. # Python Integration
   Open a new "Terminal" pane on Visual Studio Code.

   Mac machines:

   # Create virtual environment
    python3 -m venv .venv

    # Activate (macOS / Linux)
    source .venv/bin/activate
    OR
    # Activate (Windows)
    .venv\Scripts\activate

    # Install Ollama Python client
    pip install -r requirements.txt

3. # Load sentence transformer model locally by running the code in Python file:
   -- local_embedding_model.py (Open the file and click on RUN icon / command on the top) 

   OR

   simply run below command from your project root directory

   python "local_embedding_model.py"

   If on Mac the above command doesn't work, then run below command

   python3 "local_embedding_model.py"

   Make sure, this generates "models" folder on your drive in the project structure

4. Install local LLM server (Ollama3 / Mistral) on Mac / Windows

    # Install Homebrew (skip if already installed) on VSC terminal
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

    # Install Ollama
    brew install ollama

    # Start Ollama server. Make sure this command keeps running on a terminal till the time your solution is being actively used.
    ollama serve

    # Verify installation
    ollama list

    For windows

    # Install Ollama from:
    # https://ollama.com/download
    # Run the installer first, then execute below commands.

    ollama serve

    # Pull and run a model
    ollama run mistral

    # Verify installation
    ollama list

4. # Test the local LLM by running the code in file "test_ollama_model.py"
    Run following command on new terminal

    python "test_ollama_model.py"

5. # Command to run the application on a new Terminal
   streamlit run app/streamlit_app.py

   But before executing the solution, make sure all the files under 
   inputs/processed/shortlisted
   inputs/processed/review
   inputs/processed/rejected

   are cleaned because already processed files would not be re-processed.

6. Once the execution is done, you will also be able to see output files under:
outputs/runs/runs and 
outputs/latest folders.
