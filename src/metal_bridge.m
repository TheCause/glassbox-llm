#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    NSArray<id<MTLComputePipelineState>>* pipelines;
} MetalProgramHandle;

static id<MTLDevice> shared_device(void) {
    static id<MTLDevice> dev = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        dev = MTLCreateSystemDefaultDevice();
    });
    return dev;
}

int tinygrad_metal_available(char* name_buf, int buf_len) {
    @autoreleasepool {
        id<MTLDevice> dev = shared_device();
        if (!dev) return 0;
        if (name_buf && buf_len > 0) {
            const char* cname = [[dev name] UTF8String];
            if (cname) {
                strncpy(name_buf, cname, (size_t)(buf_len - 1));
                name_buf[buf_len - 1] = '\0';
            }
        }
        return 1;
    }
}

void* tinygrad_metal_compile(
    const char* msl_src,
    const char* const* fn_names,
    int n_fns,
    char* err_buf,
    int err_len
) {
    @autoreleasepool {
        id<MTLDevice> dev = shared_device();
        if (!dev) {
            if (err_buf && err_len > 0) {
                snprintf(err_buf, (size_t)err_len, "Aucun GPU Metal disponible");
            }
            return NULL;
        }

        NSString* source = [NSString stringWithUTF8String:msl_src];
        NSError* error = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [dev newLibraryWithSource:source options:opts error:&error];
        if (!lib) {
            if (err_buf && err_len > 0) {
                const char* msg = error ? [[error localizedDescription] UTF8String] : "erreur inconnue";
                snprintf(err_buf, (size_t)err_len, "Compilation MSL échouée: %s", msg ? msg : "");
            }
            return NULL;
        }

        NSMutableArray<id<MTLComputePipelineState>>* pipes = [NSMutableArray arrayWithCapacity:(NSUInteger)n_fns];
        for (int i = 0; i < n_fns; i++) {
            NSString* fname = [NSString stringWithUTF8String:fn_names[i]];
            id<MTLFunction> fn = [lib newFunctionWithName:fname];
            if (!fn) {
                if (err_buf && err_len > 0) {
                    snprintf(err_buf, (size_t)err_len, "Fonction MSL introuvable: %s", fn_names[i]);
                }
                return NULL;
            }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&error];
            if (!pso) {
                if (err_buf && err_len > 0) {
                    const char* msg = error ? [[error localizedDescription] UTF8String] : "erreur pipeline";
                    snprintf(err_buf, (size_t)err_len, "Pipeline MSL échoué (%s): %s", fn_names[i], msg ? msg : "");
                }
                return NULL;
            }
            [pipes addObject:pso];
        }

        MetalProgramHandle* handle = (MetalProgramHandle*)calloc(1, sizeof(MetalProgramHandle));
        handle->device = dev;
        handle->queue = [dev newCommandQueue];
        handle->library = lib;
        handle->pipelines = pipes;
        // Retain explicitement pour survie hors autoreleasepool (ARC off -> compilé sans -fobjc-arc)
        [handle->queue retain];
        [handle->library retain];
        [handle->pipelines retain];
        return (void*)handle;
    }
}

int tinygrad_metal_run(
    void* prog_ptr,
    int fn_idx,
    const float* const* inputs,
    const size_t* in_lens,
    int n_inputs,
    float* output,
    size_t out_len
) {
    @autoreleasepool {
        if (!prog_ptr) return -1;
        MetalProgramHandle* handle = (MetalProgramHandle*)prog_ptr;
        if (fn_idx < 0 || fn_idx >= (int)[handle->pipelines count]) return -2;
        if (out_len == 0) return 0;

        id<MTLComputePipelineState> pso = handle->pipelines[(NSUInteger)fn_idx];
        id<MTLCommandBuffer> cmd = [handle->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];

        NSMutableArray<id<MTLBuffer>>* keep_alive = [NSMutableArray arrayWithCapacity:(NSUInteger)(n_inputs + 1)];
        for (int i = 0; i < n_inputs; i++) {
            size_t bytes = (in_lens[i] > 0 ? in_lens[i] : 1) * sizeof(float);
            id<MTLBuffer> buf = [handle->device newBufferWithBytes:inputs[i]
                                                            length:bytes
                                                           options:MTLResourceStorageModeShared];
            [enc setBuffer:buf offset:0 atIndex:(NSUInteger)i];
            [keep_alive addObject:buf];
            [buf release];
        }

        size_t out_bytes = out_len * sizeof(float);
        id<MTLBuffer> out_buf = [handle->device newBufferWithLength:out_bytes
                                                            options:MTLResourceStorageModeShared];
        [enc setBuffer:out_buf offset:0 atIndex:(NSUInteger)n_inputs];

        NSUInteger tg = [pso maxTotalThreadsPerThreadgroup];
        if (tg > 256) tg = 256;
        if (tg > out_len) tg = (NSUInteger)out_len;
        if (tg == 0) tg = 1;

        MTLSize gridSize = MTLSizeMake((NSUInteger)out_len, 1, 1);
        MTLSize tgSize = MTLSizeMake(tg, 1, 1);
        [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        memcpy(output, [out_buf contents], out_bytes);
        [out_buf release];
        return 0;
    }
}

void tinygrad_metal_free(void* prog_ptr) {
    @autoreleasepool {
        if (!prog_ptr) return;
        MetalProgramHandle* handle = (MetalProgramHandle*)prog_ptr;
        [handle->pipelines release];
        [handle->library release];
        [handle->queue release];
        free(handle);
    }
}
