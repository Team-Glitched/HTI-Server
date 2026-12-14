// Jenkins (parafara) multibranch pipeline; Terraform only discovers main. The image is built on the Narackrock
// Docker host itself (Proxmox CT 102, DOCKER_HOST over SSH) and stays in its local image store as
// narackrock-hti:<commit>, so no registry is used. deploy/deploy.sh then moves the Compose project
// narackrock-hti (deploy/compose.yaml) to that tag after its health check passes, or rolls back.
// Credentials: agent-ssh (SSH key for root on CT 102).
pipeline {
  agent { label 'docker' }

  options {
    disableConcurrentBuilds()
    timeout(time: 90, unit: 'MINUTES')
    buildDiscarder(logRotator(numToKeepStr: '20'))
  }

  environment {
    DEPLOY_HOST = '10.42.1.2'
    SERVICE = 'hti'
  }

  stages {
    stage('Build and deploy') {
      when { branch 'main' }
      steps {
        script {
          env.TAG = env.GIT_COMMIT.take(12)
          env.IMAGE = "narackrock-${env.SERVICE}:${env.TAG}"
        }
        withCredentials([
          sshUserPrivateKey(credentialsId: 'agent-ssh', keyFileVariable: 'SSH_KEY', passphraseVariable: 'SSH_PASSPHRASE'),
        ]) {
          sh '''#!/bin/bash
            set -euo pipefail
            # Load the (passphrase-protected) key into a private ssh-agent; host keys come from /etc/ssh/ssh_known_hosts.
            eval "$(ssh-agent -s)" > /dev/null
            askpass=$(mktemp)
            trap 'rm -f "$askpass"; ssh-agent -k > /dev/null' EXIT
            printf '#!/bin/sh\\nprintf "%%s\\\\n" "$SSH_PASSPHRASE"\\n' > "$askpass"
            chmod 0700 "$askpass"
            SSH_ASKPASS="$askpass" SSH_ASKPASS_REQUIRE=force DISPLAY=none ssh-add "$SSH_KEY" < /dev/null
            remote() { ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "root@$DEPLOY_HOST" "$@"; }

            DOCKER_HOST="ssh://root@$DEPLOY_HOST" docker build --pull --tag "$IMAGE" .

            dir="/opt/narackrock/$SERVICE"
            remote "install -d -m 0700 '$dir'"
            remote "cat > '$dir/compose.yaml.new' && mv '$dir/compose.yaml.new' '$dir/compose.yaml'" < deploy/compose.yaml
            remote sh -s -- "$SERVICE" "$TAG" < deploy/deploy.sh
          '''
        }
      }
    }
  }
}
