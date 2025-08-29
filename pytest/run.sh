cd /home/coder/project/workspace/Project || exit 1
cp /home/coder/project/workspace/pytest/tests.py /home/coder/project/workspace/Project/tests.py
cd /home/coder/project/workspace/Project
pip install pytest
python3 -W ignore -m pytest tests.py -v