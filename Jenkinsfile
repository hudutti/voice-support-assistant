pipeline {
  agent { docker { image 'python:3.12-slim' } }
  stages {
    stage('Install') { steps { sh 'pip install -r requirements.txt' } }
    stage('Test')    { steps { sh 'pytest -q' } }
  }
}
