program pasllmimage;
{$i PasLLM.inc}

uses {$ifdef unix}cthreads,{$endif}
     Classes,SysUtils,StrUtils,PasMP,PasLLM.Types,PasLLM.Image,PasLLM.Image.Generation,
     PasLLM.Backend.GPU,{$ifdef darwin}PasLLM.Backend.Metal,{$endif}
     {$ifdef fpc}FPImage,FPReadPNG,FPReadJPEG,FPWritePNG,{$endif}PasLLM.Backend.Vulkan,PasLLM.SafeTensors;

type TConsoleProgress=class
      public
       Started:TPasLLMUInt64;
       function Update(const aStage:TPasLLMImageStage;const aCompleted,aTotal:TPasLLMInt32):boolean;
     end;

function TConsoleProgress.Update(const aStage:TPasLLMImageStage;const aCompleted,aTotal:TPasLLMInt32):boolean;
const Names:array[TPasLLMImageStage] of string=('Text encoder','Denoiser','VAE decoder','VAE image encoder','Prompt upsampler',
                                               'Prompt input tokens');
begin
 result:=true;
 if (aStage=TPasLLMImageStage.PromptPrefill) and (aCompleted>1) and (aCompleted<aTotal) and ((aCompleted mod 32)<>0) then begin
  exit;
 end;

 writeln(ErrOutput,Names[aStage],' ',aCompleted,'/',aTotal,' (',(TThread.GetTickCount64-Started) div 1000,' s)');
 Flush(ErrOutput);
end;

function LoadReference(const aPath:string):TPasLLMImagePixels;
{$ifdef fpc}
var Bitmap:TFPCompactImgRGBA8Bit;
    Color:TFPColor;
    X,Y:TPasLLMInt32;
    Offset:TPasLLMSizeInt;
{$endif}
begin

 result:=Default(TPasLLMImagePixels);
 {$ifdef fpc}
 Bitmap:=TFPCompactImgRGBA8Bit.Create(0,0);
 try
  if not Bitmap.LoadFromFile(aPath) then begin
   raise EReadError.Create('Cannot load reference image '+aPath);
  end;
  result.Width:=Bitmap.Width;
  result.Height:=Bitmap.Height;
  SetLength(result.RGBA,PasLLMImageValueCount(result.Width,result.Height,4,1));

  Offset:=0;
  for Y:=0 to result.Height-1 do begin
   for X:=0 to result.Width-1 do begin
    Color:=Bitmap.Colors[X,Y];
    result.RGBA[Offset]:=Color.Red shr 8;
    result.RGBA[Offset+1]:=Color.Green shr 8;
    result.RGBA[Offset+2]:=Color.Blue shr 8;
    result.RGBA[Offset+3]:=Color.Alpha shr 8;
    inc(Offset,4);
   end;
  end;
 finally
  Bitmap.Free;
 end;
 {$else}
 raise EReadError.Create('Use an FPC build to decode PNG/JPEG reference files');
 {$endif}

end;

function ReadPrompt(const aPath:string):TPasLLMUTF8String;
var Stream:TFileStream;
begin

 Stream:=TFileStream.Create(aPath,fmOpenRead or fmShareDenyWrite);
 try
  if Stream.Size>high(TPasLLMInt32) then begin
   raise EReadError.Create('Prompt file is too large');
  end;
  result:='';
  SetLength(result,Stream.Size);
  if length(result)>0 then begin
   Stream.ReadBuffer(result[1],length(result));
  end;
 finally
  Stream.Free;
 end;

end;

procedure SaveImage(const aPath:string;const aPixels:TPasLLMImagePixels);
var Stream:TFileStream;
    Header:AnsiString;
    {$ifdef fpc}
    Bitmap:TFPCompactImgRGBA8Bit;
    Writer:TFPWriterPNG;
    Color:TFPColor;
    X,Y:TPasLLMInt32;
    Offset:TPasLLMSizeInt;
    {$endif}
begin

 aPixels.Validate;
 {$ifdef fpc}
 if SameText(ExtractFileExt(aPath),'.png') then begin
  Bitmap:=TFPCompactImgRGBA8Bit.Create(aPixels.Width,aPixels.Height);
  try
   Offset:=0;
   for Y:=0 to aPixels.Height-1 do begin
    for X:=0 to aPixels.Width-1 do begin
     Color.Red:=aPixels.RGBA[Offset]*257;
     Color.Green:=aPixels.RGBA[Offset+1]*257;
     Color.Blue:=aPixels.RGBA[Offset+2]*257;
     Color.Alpha:=aPixels.RGBA[Offset+3]*257;
     Bitmap.Colors[X,Y]:=Color;
     inc(Offset,4);
    end;
   end;

   Writer:=TFPWriterPNG.Create;
   try
    Writer.UseAlpha:=true;
    Writer.WordSized:=false;
    Bitmap.SaveToFile(aPath,Writer);
   finally
    Writer.Free;
   end;
  finally
   Bitmap.Free;
  end;
  exit;
 end;
 {$endif}

 if not SameText(ExtractFileExt(aPath),'.pam') then begin
  raise Exception.Create('Expected a .pam output file or an FPC build for .png');
 end;
 Header:='P7'#10'WIDTH '+AnsiString(IntToStr(aPixels.Width))+#10'HEIGHT '+AnsiString(IntToStr(aPixels.Height))+
         #10'DEPTH 4'#10'MAXVAL 255'#10'TUPLTYPE RGB_ALPHA'#10'ENDHDR'#10;
 Stream:=TFileStream.Create(aPath,fmCreate);
 try
  Stream.WriteBuffer(Header[1],length(Header));
  Stream.WriteBuffer(aPixels.RGBA[0],length(aPixels.RGBA));
 finally
  Stream.Free;
 end;

end;

procedure Run;
var Model:TPasLLMImageModel;
    Matched:boolean;
    Request:TPasLLMImageRequest;
    Execution:TPasLLMImageExecution;
    Images:TPasLLMImageLayers;
    Mask,Depth:TPasLLMImagePixels;
    OutputName,Device,Option,Value,NoiseName,LayerName,ConfigDirectory,RefinerConfigDirectory:string;
    NoiseFile:TPasLLMSafeTensors;
    NoiseTensor,PosteriorTensor:TPasLLMSafeTensorsTensor;
    CPUText,CPUDecoder:boolean;
    Progress:TConsoleProgress;
    Context:TPasLLMGPUContext;
    GPU:TPasLLMBackendGPU;
    Format:TFormatSettings;
    Index:TPasLLMInt32;
    Pixel:TPasLLMSizeInt;
begin

 if (ParamCount=0) or (ParamStr(1)='--help') then begin
  writeln('pasllmimage ENGINE --model DIR --prompt TEXT --output FILE.png');
  write('  Engines:');
  for Model:=low(TPasLLMImageModel) to high(TPasLLMImageModel) do begin
   write(' ',PasLLMImageModelNames[Model]);
  end;
  writeln;
  writeln('  --device cpu|vulkan|metal    --cpu-text    --cpu-vae');
  writeln('  --negative TEXT    --width PIXELS    --height PIXELS    --steps N    --seed N    --guidance N');
  writeln('  --prompt-file FILE    UTF-8 prompt or compiled MOSS layout');
  writeln('  --boxes FILE          FLUX.3 JSON box list for the prompt and reference images');
  writeln('  --upsampler DIR       FLUX.3 PUP or Qwen-Image 2.1 text/edit prompt enhancer');
  writeln('  --config DIR          Config, tokenizers and any external encoders for a single-file SD/SDXL/SD3 --model FILE');
  writeln('  --refiner-config DIR  Config and tokenizer directory for a single-file SDXL --refiner FILE');
  writeln('  --reference IMAGE     PNG/JPEG; repeat for multiple input images');
  writeln('  --layers N            Qwen Image Layered output count; files are numbered from 1');
  writeln('  --caption-language zh|en  Layered automatic caption language when --prompt is omitted (default zh)');
  writeln('  --resolution N        Qwen reference resolution (Layered: 640, 1024, or 0 for input size)');
  writeln('  --source IMAGE        Stable Diffusion image-to-image input');
  writeln('  --mask IMAGE          Inpainting mask, white pixels are regenerated');
  writeln('  --strength N          Image-to-image denoising strength (default 0.8)');
  writeln('  --refiner DIR         SDXL refiner checkpoint; --refiner-start N selects the split (default 0.8)');
  writeln('  --controlnet DIR|FILE --control-image IMAGE    SD3.5 Large Canny, depth or blur weights and prepared map');
  writeln('  --control-scale N     ControlNet residual scale (default 1)');
  writeln('  --depth-map IMAGE     Depth map for a classic SD2 depth checkpoint, used with --source');
  writeln('  --noise-level N       Conditioning noise level for sd-x4 (default 20)');
  writeln('  --lora FILE --lora-strength N    Stable Diffusion LoRA and scale (default 1)');
  writeln('  --noise FILE.safetensors    Use the HWC tensor named noise as the initial latent.');
  writeln('                         SD3.5 ControlNet also accepts control_posterior (batch, height, width, channels).');
  writeln('  The output may also be FILE.pam.');
  exit;
 end;

 Matched:=false;
 for Model:=low(TPasLLMImageModel) to high(TPasLLMImageModel) do begin
  if ParamStr(1)=PasLLMImageModelNames[Model] then begin
   Matched:=true;
   Request:=TPasLLMImageRequest.Defaults(Model);
   break;
  end;
 end;
 if not Matched then begin
  raise Exception.Create('Unknown image model '+ParamStr(1));
 end;
 Device:='cpu';
 CPUText:=false;
 CPUDecoder:=false;
 OutputName:='';
 NoiseName:='';
 Format:=TFormatSettings.Invariant;
 Format.DecimalSeparator:='.';
 Index:=2;

 while Index<=ParamCount do begin

  Option:=ParamStr(Index);
  inc(Index);
  if Option='--cpu-text' then begin
   CPUText:=true;
   continue;
  end;
  if Option='--cpu-vae' then begin
   CPUDecoder:=true;
   continue;
  end;

  if Index>ParamCount then begin
   raise Exception.Create('Missing value for '+Option);
  end;
  Value:=ParamStr(Index);
  inc(Index);

  if Option='--model' then begin
   Request.Directory:=Value;
  end else if Option='--config' then begin
   ConfigDirectory:=Value;
  end else if Option='--refiner-config' then begin
   RefinerConfigDirectory:=Value;
  end else if Option='--prompt' then begin
   Request.Prompt:=Value;
  end else if Option='--prompt-file' then begin
   Request.Prompt:=ReadPrompt(Value);
  end else if Option='--boxes' then begin
   Request.BoxesJSON:=ReadPrompt(Value);
  end else if Option='--upsampler' then begin
   Request.UpsamplerDirectory:=Value;
  end else if Option='--reference' then begin
   SetLength(Request.References,length(Request.References)+1);
   Request.References[high(Request.References)]:=LoadReference(Value);
  end else if Option='--layers' then begin
   if Request.Model<>TPasLLMImageModel.QwenImageLayered then begin
    raise Exception.Create('--layers requires qwen-image-layered');
   end;
   Request.LayerCount:=StrToInt(Value);
  end else if Option='--caption-language' then begin
   if (Request.Model<>TPasLLMImageModel.QwenImageLayered) or ((Value<>'zh') and (Value<>'en')) then begin
    raise Exception.Create('--caption-language requires qwen-image-layered and zh or en');
   end;
   Request.EnglishLayerCaption:=Value='en';
  end else if Option='--resolution' then begin
   if not (Request.Model in [TPasLLMImageModel.QwenImageLayered,TPasLLMImageModel.QwenImage21]) then begin
    raise Exception.Create('--resolution requires qwen-image-layered or qwen-image-2.1');
   end;
   Request.ReferenceResolution:=StrToInt(Value);
  end else if Option='--source' then begin
   Request.Source:=LoadReference(Value);
  end else if Option='--mask' then begin
   Mask:=LoadReference(Value);
  end else if Option='--strength' then begin
   Request.Strength:=StrToFloat(Value,Format);
  end else if Option='--refiner' then begin
   Request.RefinerDirectory:=Value;
  end else if Option='--refiner-start' then begin
   Request.RefinerStart:=StrToFloat(Value,Format);
  end else if Option='--controlnet' then begin
   Request.ControlDirectory:=Value;
  end else if Option='--control-image' then begin
   Request.ControlImage:=LoadReference(Value);
  end else if Option='--control-scale' then begin
   Request.ControlScale:=StrToFloat(Value,Format);
  end else if Option='--depth-map' then begin
   Depth:=LoadReference(Value);
   Request.DepthWidth:=Depth.Width;
   Request.DepthHeight:=Depth.Height;
   SetLength(Request.DepthMap,length(Depth.RGBA) div 4);
   for Pixel:=0 to high(Request.DepthMap) do begin
    Request.DepthMap[Pixel]:=((299*Depth.RGBA[Pixel*4])+(587*Depth.RGBA[(Pixel*4)+1])+(114*Depth.RGBA[(Pixel*4)+2]))/255000.0;
   end;
   Depth.RGBA:=nil;
  end else if Option='--lora' then begin
   Request.LoRAFile:=Value;
  end else if Option='--noise-level' then begin
   Request.UpscaleNoiseLevel:=StrToInt(Value);
  end else if Option='--lora-strength' then begin
   Request.LoRAStrength:=StrToFloat(Value,Format);
  end else if Option='--negative' then begin
   Request.NegativePrompt:=Value;
  end else if Option='--width' then begin
   Request.Width:=StrToInt(Value);
  end else if Option='--height' then begin
   Request.Height:=StrToInt(Value);
  end else if Option='--steps' then begin
   Request.Steps:=StrToInt(Value);
   if Request.Steps<=0 then begin
    raise Exception.Create('Steps must be positive');
   end;
  end else if Option='--guidance' then begin
   Request.Guidance:=StrToFloat(Value,Format);
  end else if Option='--seed' then begin
   Request.Seed:=StrToUInt64(Value);
  end else if Option='--device' then begin
   Device:=Value;
  end else if Option='--output' then begin
   OutputName:=Value;
  end else if Option='--noise' then begin
   NoiseName:=Value;
  end else begin
   raise Exception.Create('Unknown option '+Option);
  end;

 end;

 if (Request.Directory='') or (OutputName='') then begin
  raise Exception.Create('Supply --model and --output');
 end;
 if (Request.Prompt='') and (Request.Model<>TPasLLMImageModel.QwenImageLayered) then begin
  raise Exception.Create('Supply --prompt or --prompt-file');
 end;
 if ConfigDirectory<>'' then begin
  if not FileExists(Request.Directory) then begin
   raise Exception.Create('--config requires a single checkpoint file as --model');
  end;
  Request.OriginalFile:=Request.Directory;
  Request.Directory:=ConfigDirectory;
 end else if FileExists(Request.Directory) then begin
  raise Exception.Create('Supply --config DIR for this single-file checkpoint');
 end;

 if RefinerConfigDirectory<>'' then begin
  if not FileExists(Request.RefinerDirectory) then begin
   raise Exception.Create('--refiner-config requires a single checkpoint file as --refiner');
  end;
  Request.RefinerOriginalFile:=Request.RefinerDirectory;
  Request.RefinerDirectory:=RefinerConfigDirectory;
 end else if FileExists(Request.RefinerDirectory) then begin
  raise Exception.Create('Supply --refiner-config DIR for this single-file refiner');
 end;

 if not (SameText(ExtractFileExt(OutputName),'.pam') {$ifdef fpc}or SameText(ExtractFileExt(OutputName),'.png'){$endif}) then begin
  raise Exception.Create('Unsupported output file extension');
 end;
 if length(Mask.RGBA)>0 then begin
  if (Mask.Width<>Request.Source.Width) or (Mask.Height<>Request.Source.Height) then begin
   raise Exception.Create('Mask dimensions must match the source image');
  end;
  SetLength(Request.Mask,length(Mask.RGBA) div 4);
  for Pixel:=0 to high(Request.Mask) do begin
   Request.Mask[Pixel]:=((299*Mask.RGBA[Pixel*4])+(587*Mask.RGBA[(Pixel*4)+1])+(114*Mask.RGBA[(Pixel*4)+2])+500) div 1000;
  end;
  Mask.RGBA:=nil;
 end;
 if NoiseName<>'' then begin
  NoiseFile:=TPasLLMSafeTensors.Create;
  try
   NoiseFile.LoadFromFile(NoiseName);
   NoiseTensor:=NoiseFile.Find('noise');
   if (not assigned(NoiseTensor)) or (length(NoiseTensor.Shape)<>3) or
      (NoiseTensor.Shape[0]<1) or (NoiseTensor.Shape[0]>high(TPasLLMInt32)) or
      (NoiseTensor.Shape[1]<1) or (NoiseTensor.Shape[1]>high(TPasLLMInt32)) or
      ((Request.Width>0) and (Request.Height>0) and
       ((NoiseTensor.Shape[0]*Request.Width)<>(NoiseTensor.Shape[1]*Request.Height))) then begin
    raise Exception.Create('Expected a noise tensor with matching HWC latent dimensions');
   end;
   Request.InitialNoise:=NoiseTensor.ReadAsFloats;

   PosteriorTensor:=NoiseFile.Find('control_posterior');
   if assigned(PosteriorTensor) then begin
    if (length(PosteriorTensor.Shape)<>4) or (PosteriorTensor.Shape[0]<1) or (PosteriorTensor.Shape[0]>2) or
       (PosteriorTensor.Shape[1]<>NoiseTensor.Shape[0]) or (PosteriorTensor.Shape[2]<>NoiseTensor.Shape[1]) or
       (PosteriorTensor.Shape[3]<>NoiseTensor.Shape[2]) then begin
     raise Exception.Create('Expected control_posterior in BHWC order on the initial latent grid');
    end;

    Request.ControlPosteriorNoise:=PosteriorTensor.ReadAsFloats;
   end;
  finally
   NoiseFile.Free;
  end;
 end;

 Progress:=TConsoleProgress.Create;
 Progress.Started:=TThread.GetTickCount64;
 Context:=nil;
 GPU:=nil;
 Execution:=Default(TPasLLMImageExecution);
 try

  Execution.Pool:=TPasMP.Create(-1,-1,8);
  if Device='vulkan' then begin
   Context:=TPasLLMVulkanContext.Create('',false);
   GPU:=TPasLLMBackendVulkan.Create(TPasLLMVulkanContext(Context),Execution.Pool);
   writeln(ErrOutput,TPasLLMVulkanContext(Context).PhysicalDevice.DeviceName);
  end else if Device='metal' then begin
   {$ifdef darwin}
   Context:=TPasLLMMetalContext.Create;
   GPU:=TPasLLMBackendMetal.Create(TPasLLMMetalContext(Context),Execution.Pool);
   {$else}
   raise Exception.Create('Metal requires macOS');
   {$endif}
  end else if Device<>'cpu' then begin
   raise Exception.Create('Unavailable device '+Device);
  end;

  Execution.Progress:=Progress.Update;
  Execution.Denoiser:=GPU;
  if not CPUText then begin
   Execution.TextEncoder:=GPU;
  end;
  if not CPUDecoder then begin
   Execution.Decoder:=GPU;
  end;
  writeln(ErrOutput,'Text encoder: ',IfThen(assigned(Execution.TextEncoder),Device,'cpu'),
          ', denoiser: ',Device,', decoder: ',IfThen(assigned(Execution.Decoder),Device,'cpu'));
  Images:=PasLLMGenerateImage(Request,Execution);
  for Index:=0 to high(Images) do begin
   LayerName:=OutputName;
   if (length(Images)>1) or (Request.Model=TPasLLMImageModel.QwenImageLayered) then begin
    LayerName:=ChangeFileExt(OutputName,'')+'-'+IntToStr(Index+1)+ExtractFileExt(OutputName);
   end;
   SaveImage(LayerName,Images[Index]);
   writeln(ErrOutput,LayerName);
  end;

 finally
  GPU.Free;
  Context.Free;
  Execution.Pool.Free;
  Progress.Free;
 end;

end;

begin
 try
  Run;
 except
  on E:Exception do begin
   writeln(ErrOutput,E.Message);
   Halt(1);
  end;
 end;
end.
