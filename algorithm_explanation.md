# How AI Can Unscramble a Messed-Up Video
Have you ever seen a video where all the frames are mixed up, playing out of order? Imagine trying to fix that mess and put every frame back where it belongs — so the clip looks just like it did originally. That’s exactly what this AI solution does: it takes a scrambled video and puts the pieces back together, like solving a really tricky puzzle.

### The Big Idea
When you watch a normal video, each shot flows smoothly because every frame is almost the same as the one right before it. If two frames look very similar, there’s a good chance they were next to each other in the original video.

But just comparing colors or shapes isn’t enough. Instead, this method uses a smart AI tool (called ResNet-50) that’s really good at understanding what’s actually happening in pictures — like recognizing objects, textures, and lighting. For each frame, it creates a long list of numbers that act like its “signature,” capturing what’s in the scene.

### How the Algorithm Works
1. **Pull out the frames:**  
   First, the video gets split into all of its separate frames.

2. **Describe each frame:**  
   Each picture is run through the AI model, which gives a unique description of what it sees (way smarter than just looking at colors or pixels).

3. **Spot the similarities:**  
   The computer checks how closely each pair of frames matches, looking for those with the most in common.

4. **Piece it together:**  
   Starting with the pair of frames that look most alike, the algorithm builds the video back up by always adding the next most similar frame to either end of the sequence. It keeps going until all the frames are in order.

5. **Make a new video:**  
   At the end, the frames are stitched back together and saved as a smooth, continuous video again.


### Why It’s So Effective
This approach works because it looks past “surface” details and focuses on the true content of each frame. The AI model is already very good at seeing patterns the way humans do, so it can put things in the right order even if the lighting changes or there are small differences between frames. No extra training is needed — it just uses what the AI already knows.

### How Fast Is It?
On a computer, this could vary depending on the specs, but however typically for 300 frames, it shuold take less than a few minutes and however still depends on the graphic power of your system. This will be logged into the execution_time_log.txt.

### Basic Summary
- Uses a powerful image-recognizing AI to “describe” each frame
- Looks for frames that “feel” closest together
- Puts everything back in order for smooth playback
- Doesn’t need any custom training or fancy setup — it just works out of the box
