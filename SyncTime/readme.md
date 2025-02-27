# Time Synchronization
This project is used to synchronize video timestamp with the basic QR code sequence.

## Time Model
### Basic QR code
The Basic QR code provide the basic timeline $\{t^b_i\}^N_{i=0}$.
$t^b_i = frame / (fps / duration)$
Decode the QR code, (frame, fps, duration) is obtained.

### Camera $c$
The video records a continue QR code sequence. Decode it, a timeline $\bf{T}^b=\{t^{b}_i\}^{M_{b}}$ and corresponding timestamps $\bf{T}^c=\{t^c_i\}^{M_c}_{i=T}$ of the video frames.

### Alignment
The relationship of $t^b_i$ and $t^c_i$ is assumed as $t^b_i = t^c_i + \tau$.
Solve the function $\bf{T}^b= \bf{T}^c + \tau$ using least square method, $\tau$ can be obtained.

## Practical Problems
The timestamp $\bf{T}^c=\{t^c_i\}^{M_c}_{i=T}$ is not uniformed, thus use the original timestamp at best
